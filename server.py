# server.py (MCP-friendly)
import sys
import json
import traceback
import os
from typing import List, Dict, Optional, Any

# All human-readable startup logs go to stderr so MCP won't try to parse them.
print("[server startup] server process launching...", file=sys.stderr, flush=True)

# Protect import and heavy initialization so import-time errors are visible immediately.
try:
    # core libs
    import pandas as pd
    import numpy as np

    # Try to import fastmcp; if not installed, we'll print a clear error below.
    from fastmcp import FastMCP

except Exception:
    # Print full traceback to stderr and exit with non-zero code
    print("[server startup] import-time exception:", file=sys.stderr, flush=True)
    traceback.print_exc(file=sys.stderr)
    # Exit so the client can detect the process died and read stderr
    sys.exit(1)

# If we reached here imports succeeded
print("[server startup] imports OK, initializing MCP...", file=sys.stderr, flush=True)

# MCP server
mcp = FastMCP(name="Chronos Time Series Forecasting Server")
data_store: Dict[str, pd.DataFrame] = {}

# Model cache to avoid re-loading on every forecast
_model_cache: Dict[str, Any] = {}

def _log(*args, **kwargs):
    """General log to stderr."""
    print(*args, **kwargs, file=sys.stderr, flush=True)

def _log_err(*args, **kwargs):
    """Error log to stderr."""
    print(*args, **kwargs, file=sys.stderr, flush=True)

class NaivePipeline:
    def __init__(self):
        pass

    def predict_df(self, context_df, prediction_length=1, quantile_levels=None,
                   id_column="__id", timestamp_column="date", target="sales"):
        if quantile_levels is None:
            quantile_levels = [0.1, 0.5, 0.9]
        context_df[timestamp_column] = pd.to_datetime(context_df[timestamp_column])
        results = []
        for series_id, g in context_df.groupby(id_column):
            g = g.sort_values(timestamp_column)
            last_ts = g.iloc[-1][timestamp_column]
            last_val = float(g.iloc[-1][target])
            freq = None
            if len(g) >= 2:
                diffs = g[timestamp_column].diff().dropna()
                if len(diffs) >= 1:
                    freq = diffs.mode().iloc[0]
            if freq is None or pd.isnull(freq):
                freq = pd.Timedelta(days=1)
            timestamps = [last_ts + (i + 1) * freq for i in range(prediction_length)]
            for ts in timestamps:
                rec = {
                    id_column: series_id,
                    timestamp_column: pd.Timestamp(ts).isoformat(),
                    target: last_val
                }
                for q in quantile_levels:
                    rec[f"q_{q}"] = last_val
                results.append(rec)
        return pd.DataFrame(results)

class ChronosWrapper:
    """Wrapper to make real Chronos models compatible with predict_df interface"""
    def __init__(self, chronos_pipeline):
        self.pipeline = chronos_pipeline
    
    def predict_df(self, context_df, prediction_length=1, quantile_levels=None,
                   id_column="__id", timestamp_column="date", target="sales"):
        if quantile_levels is None:
            quantile_levels = [0.1, 0.5, 0.9]
        
        context_df[timestamp_column] = pd.to_datetime(context_df[timestamp_column])
        results = []
        
        for series_id, g in context_df.groupby(id_column):
            g = g.sort_values(timestamp_column)
            
            # Extract the time series values
            ts_values = g[target].values.astype(float)
            
            # Use the real Chronos pipeline to predict
            try:
                # Chronos/torch usage may vary depending on pipeline implementation
                import torch
                ts_tensor = torch.tensor(ts_values).unsqueeze(0)  # Add batch dimension
                
                # Generate forecast (pipeline API may differ; adjust if necessary)
                forecast = self.pipeline.predict(
                    context=ts_tensor,
                    prediction_length=prediction_length,
                    num_samples=100  # Number of samples for quantile estimation
                )
                
                # Convert forecast to numpy and compute quantiles
                forecast_np = forecast.numpy().squeeze(0)  # Remove batch dimension
                quantile_values = np.quantile(forecast_np, quantile_levels, axis=0)
                
                # Generate future timestamps
                last_ts = g.iloc[-1][timestamp_column]
                freq = pd.Timedelta(days=1)  # Default to daily
                if len(g) >= 2:
                    diffs = g[timestamp_column].diff().dropna()
                    if len(diffs) >= 1:
                        freq = diffs.mode().iloc[0]
                
                timestamps = [last_ts + (i + 1) * freq for i in range(prediction_length)]
                
                # Create result records
                for i, ts in enumerate(timestamps):
                    rec = {
                        id_column: series_id,
                        timestamp_column: pd.Timestamp(ts).isoformat(),
                        target: float(quantile_values[len(quantile_levels)//2, i])  # Use median as main prediction
                    }
                    for j, q in enumerate(quantile_levels):
                        rec[f"q_{q}"] = float(quantile_values[j, i])
                    results.append(rec)
                    
            except Exception as e:
                _log_err(f"[chronos wrapper] Error in prediction: {e}")
                _log_err(traceback.format_exc())
                # Fallback to naive prediction for this series
                last_val = float(g.iloc[-1][target])
                last_ts = g.iloc[-1][timestamp_column]
                freq = pd.Timedelta(days=1)
                if len(g) >= 2:
                    diffs = g[timestamp_column].diff().dropna()
                    if len(diffs) >= 1:
                        freq = diffs.mode().iloc[0]
                
                timestamps = [last_ts + (i + 1) * freq for i in range(prediction_length)]
                for ts in timestamps:
                    rec = {
                        id_column: series_id,
                        timestamp_column: pd.Timestamp(ts).isoformat(),
                        target: last_val
                    }
                    for q in quantile_levels:
                        rec[f"q_{q}"] = last_val
                    results.append(rec)
        
        return pd.DataFrame(results)

def _get_pipeline(model_name: str, device: str):
    # Sanitize model name (remove extra quotes that MCP Inspector might add)
    model_name = model_name.strip('"\'')
    
    cache_key = f"{model_name}::{device}"
    if cache_key in _model_cache:
        _log(f"[model cache] returning cached pipeline for {cache_key}")
        return _model_cache[cache_key]

    if model_name.lower() == "naive":
        _log("[model loader] using NaivePipeline (fast fallback)")
        _model_cache[cache_key] = NaivePipeline()
        return _model_cache[cache_key]

    try:
        _log(f"[model loader] loading model '{model_name}' on device '{device}'... (this may take a while)")
        device_map = {"": device}
        # Import chronos inside try so missing deps produce tracebacks visible to the user
        from chronos import Chronos2Pipeline, BaseChronosPipeline
        if "chronos-2" in model_name:
            raw_pipeline = Chronos2Pipeline.from_pretrained(model_name, device_map=device_map)
        else:
            raw_pipeline = BaseChronosPipeline.from_pretrained(model_name, device_map=device_map)
        
        # Wrap the raw pipeline to make it compatible with predict_df interface
        wrapped_pipeline = ChronosWrapper(raw_pipeline)
        _model_cache[cache_key] = wrapped_pipeline
        _log(f"[model loader] model '{model_name}' loaded, wrapped, and cached.")
        return wrapped_pipeline
    except Exception as e:
        _log_err(f"[model loader] Exception while loading model '{model_name}': {type(e).__name__}: {e}")
        _log_err(traceback.format_exc())
        _log_err(f"[model loader] Falling back to naive model due to error")
        # Fallback to naive model if real model fails
        _log("[model loader] using NaivePipeline (fallback due to model loading error)")
        naive_pipeline = NaivePipeline()
        _model_cache[cache_key] = naive_pipeline
        return naive_pipeline

@mcp.tool
def load_csv(data_id: str, file_path: str, date_column: Optional[str] = None, parse_dates: bool = True) -> Dict[str, Any]:
    print("working on the load csv part")
    try:
        if not os.path.exists(file_path):
            return {"error": f"File not found: {file_path}"}
        if parse_dates and date_column:
            df = pd.read_csv(file_path, parse_dates=[date_column])
        else:
            df = pd.read_csv(file_path)
        data_store[data_id] = df
        return {
            "data_id": data_id,
            "shape": df.shape,
            "columns": [{"name": c, "dtype": str(df[c].dtype)} for c in df.columns],
            "head": df.head(5).to_dict(orient="records"),
        }
    except Exception as e:
        _log_err(f"[load_csv] exception: {e}")
        _log_err(traceback.format_exc())
        return {"error": str(e)}

@mcp.tool
def list_columns(data_id: str) -> Dict[str, Any]:
    if data_id not in data_store:
        return {"error": f"Dataset '{data_id}' not found"}
    df = data_store[data_id]
    return {
        "data_id": data_id,
        "columns": [
            {
                "name": c,
                "dtype": str(df[c].dtype),
                "nulls": int(df[c].isnull().sum()),
                "unique": int(df[c].nunique()),
            }
            for c in df.columns
        ],
    }

@mcp.tool
def load_model(model_name: str = "amazon/naive", device: str = "cpu") -> Dict[str, Any]:
    try:
        _get_pipeline(model_name, device)
        return {"model": model_name, "status": "loaded"}
    except Exception as e:
        _log_err(traceback.format_exc())
        return {"error": f"{type(e).__name__}: {str(e)}"}

@mcp.tool
def forecast(
    data_id: str,
    timestamp_column: str,
    target_column: str,
    prediction_length: int = 30,
    id_column: Optional[str] = None,
    covariate_columns: Optional[List[str]] = None,
    model_name: str = "amazon/chronos-t5-tiny",
    quantile_levels: Optional[List[float]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    _log(f"[forecast] calling tool with args: {locals()}")
    if quantile_levels is None:
        quantile_levels = [0.1, 0.5, 0.9]
    if data_id not in data_store:
        return {"error": f"Dataset '{data_id}' not found"}
    df = data_store[data_id].copy()
    missing = []
    for col in [timestamp_column, target_column] + ([id_column] if id_column else []) + (covariate_columns or []):
        if col and col not in df.columns:
            missing.append(col)
    if missing:
        return {"error": f"Missing columns: {missing}"}
    try:
        _log(f"[forecast] preparing data for '{data_id}', model='{model_name}', prediction_length={prediction_length}")
        df[timestamp_column] = pd.to_datetime(df[timestamp_column])
        df = df.sort_values(timestamp_column)
        if not id_column:
            df["__id"] = "series_1"
            id_column = "__id"
        cols = [id_column, timestamp_column, target_column] + (covariate_columns or [])
        context_df = df[cols]
        pipeline = _get_pipeline(model_name, device)
        _log("[forecast] calling pipeline.predict_df(...) (this may take time for large models)")
        pred_df = pipeline.predict_df(
            context_df,
            prediction_length=prediction_length,
            quantile_levels=quantile_levels,
            id_column=id_column,
            timestamp_column=timestamp_column,
            target=target_column,
        )
        _log("[forecast] pipeline.predict_df completed")
        return {
            "model": model_name,
            "prediction_length": prediction_length,
            "quantile_levels": quantile_levels,
            "forecast": pred_df.to_dict(orient="records"),
        }
    except Exception as e:
        _log_err(f"[forecast] Exception: {type(e).__name__}: {e}")
        _log_err(traceback.format_exc())
        return {"error": f"{type(e).__name__}: {str(e)}"}

def run_server():
    _log("[server] starting MCP server (stdio transport)...")
    mcp.run()

if __name__ == "__main__":
    run_server()
