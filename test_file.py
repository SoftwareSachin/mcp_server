#!/usr/bin/env python3
"""
Test script for using Chronos FastMCP server with MCP Inspector

To use MCP Inspector with this server:

1. Install MCP Inspector:
   npm install -g @modelcontextprotocol/inspector

2. Run the inspector:
   mcp-inspector

3. In the inspector UI:
   - Server Command: python
   - Server Args: ["server.py"]
   - Working Directory: (current directory)
   - Environment Variables: {"PYTHONUNBUFFERED": "1"}

4. Connect and test the tools:
   - load_csv
   - list_columns  
   - load_model (optional, for pre-loading)
   - forecast
"""

import json
from pathlib import Path

def create_sample_data():
    """Create sample CSV data for testing"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Create a larger sample dataset for better testing
    sales_file = data_dir / "sales.csv"
    sample_data = """date,sales
2023-01-01,100
2023-01-02,120
2023-01-03,130
2023-01-04,110
2023-01-05,140
2023-01-06,135
2023-01-07,125
2023-01-08,145
2023-01-09,155
2023-01-10,150
2023-01-11,160
2023-01-12,165
2023-01-13,170
2023-01-14,175
2023-01-15,180
2023-01-16,185
2023-01-17,190
2023-01-18,195
2023-01-19,200
2023-01-20,205"""
    
    with open(sales_file, 'w') as f:
        f.write(sample_data)
    
    print(f"Created sample data: {sales_file.absolute()}")
    return str(sales_file.absolute())

def print_test_commands(file_path):
    """Print example commands to test in MCP Inspector"""
    
    print("\n" + "="*60)
    print("MCP INSPECTOR TEST COMMANDS")
    print("="*60)
    
    print("\n1. Load CSV:")
    load_csv_cmd = {
        "name": "load_csv",
        "arguments": {
            "data_id": "sales",
            "file_path": file_path,
            "date_column": "date",
            "parse_dates": True
        }
    }
    print(json.dumps(load_csv_cmd, indent=2))
    
    print("\n2. List Columns:")
    list_columns_cmd = {
        "name": "list_columns",
        "arguments": {
            "data_id": "sales"
        }
    }
    print(json.dumps(list_columns_cmd, indent=2))
    
    print("\n3. Load Model (optional - for faster subsequent forecasts):")
    load_model_cmd = {
        "name": "load_model",
        "arguments": {
            "model_name": "naive",  # Use fast naive model for testing
            "device": "cpu"
        }
    }
    print(json.dumps(load_model_cmd, indent=2))
    
    print("\n4. Forecast (with naive model for speed):")
    forecast_cmd = {
        "name": "forecast",
        "arguments": {
            "data_id": "sales",
            "timestamp_column": "date",
            "target_column": "sales",
            "prediction_length": 7,
            "model_name": "naive",  # Fast model for testing
            "device": "cpu"
        }
    }
    print(json.dumps(forecast_cmd, indent=2))
    
    print("\n5. Forecast (with real Chronos model):")
    forecast_chronos_cmd = {
        "name": "forecast",
        "arguments": {
            "data_id": "sales",
            "timestamp_column": "date",
            "target_column": "sales",
            "prediction_length": 7,
            "model_name": "amazon/chronos-t5-tiny",  # Small real model
            "device": "cpu"
        }
    }
    print(json.dumps(forecast_chronos_cmd, indent=2))
    
    print("\n" + "="*60)
    print("SETUP INSTRUCTIONS")
    print("="*60)
    print("\n1. Install MCP Inspector:")
    print("   npm install -g @modelcontextprotocol/inspector")
    print("\n2. Start MCP Inspector:")
    print("   mcp-inspector")
    print("\n3. Configure server in inspector:")
    print("   - Server Command: python")
    print("   - Server Args: [\"server.py\"]")
    print("   - Working Directory: (current directory)")
    print("   - Environment: {\"PYTHONUNBUFFERED\": \"1\"}")
    print("\n4. Connect and test the tools above!")
    print("\n" + "="*60)

if __name__ == "__main__":
    print("Setting up MCP Inspector test environment...")
    file_path = create_sample_data()
    print_test_commands(file_path)
