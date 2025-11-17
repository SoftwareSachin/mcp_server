# mcp_client.py (fixed: prefer '{' as JSON start to avoid mis-parsing server log '[')
import json
import subprocess
import sys
import time
import threading
import queue
import os
from pathlib import Path
from openai import AzureOpenAI

class ChronosClient:
    def __init__(self, server_script="server.py", debug=True):
        self.server_script = server_script
        self.process = None
        self.request_id = 1
        self.initialized = False
        self.debug = debug

        # Initialize Azure OpenAI client
        self.client = AzureOpenAI(
            api_key=os.getenv("AZURE_GPT_4O_KEY"),
            api_version=os.getenv("AZURE_GPT_4O_VERSION", "2024-08-01-preview"),
            azure_endpoint=os.getenv("AZURE_GPT_4O_URL"),
        )
        self.model = "gpt-4o"  # Model deployment name in Azure OpenAI

        self._stdout_q = queue.Queue()
        self._stderr_q = queue.Queue()
        self._stdout_buffer = ""

    def start_server(self):
        if self.process is not None:
            return
        print("Starting MCP server (unbuffered)...")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.process = subprocess.Popen(
            [sys.executable, "-u", self.server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env
        )
        t_out = threading.Thread(target=self._stdout_reader, daemon=True)
        t_err = threading.Thread(target=self._stderr_reader, daemon=True)
        t_out.start()
        t_err.start()
        time.sleep(0.5)
        self._initialize_mcp()

    def _stdout_reader(self):
        try:
            for line in self.process.stdout:
                self._stdout_q.put(line)
                if self.debug:
                    stripped = line.rstrip("\n")
                    print(f"[server stdout] {stripped}")
        except Exception as e:
            print(f"[stdout_reader] exception: {e}")

    def _stderr_reader(self):
        try:
            for line in self.process.stderr:
                self._stderr_q.put(line)
                stripped = line.rstrip("\n")
                print(f"[server stderr] {stripped}")
        except Exception as e:
            print(f"[stderr_reader] exception: {e}")

    def _initialize_mcp(self):
        print("Initializing MCP connection...")
        
        # Check if required environment variables are set
        required_vars = ["AZURE_GPT_4O_KEY", "AZURE_GPT_4O_URL"]
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        if missing_vars:
            raise EnvironmentError(f"Missing required environment variables: {', '.join(missing_vars)}")
            
        init_request = {
            "jsonrpc": "2.0",
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "chronos-client", "version": "1.0.0"}
            },
            "id": self.request_id
        }
        self.request_id += 1
        self._send_message(init_request)
        init_response = self._read_response(timeout=45)  # slightly longer init timeout
        print(f"Initialize response: {init_response}")
        if init_response is None:
            raise RuntimeError("No initialize response received from server.")
        if "error" in init_response:
            raise RuntimeError(f"MCP initialization failed: {init_response['error']}")
        initialized_notification = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        }
        self._send_message(initialized_notification)
        print("MCP initialization complete")
        self.initialized = True

    async def get_chat_completion(self, messages, temperature=0.7, max_tokens=1000):
        """Get a chat completion from Azure OpenAI GPT-4o"""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=0.95,
                frequency_penalty=0,
                presence_penalty=0,
                stop=None
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error getting chat completion: {str(e)}")
            raise

    def _send_message(self, message):
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("Server process not started or stdin closed.")
        message_str = json.dumps(message)
        print(f"[client -> server] {message_str}")
        try:
            self.process.stdin.write(message_str + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as e:
            raise RuntimeError(f"Broken pipe writing to server stdin: {e}")

    def _read_response(self, timeout=30):
        start = time.time()
        decoder = json.JSONDecoder()

        while True:
            if self.process.poll() is not None:
                stderr_all = []
                try:
                    while not self._stderr_q.empty():
                        stderr_all.append(self._stderr_q.get_nowait())
                except queue.Empty:
                    pass
                raise RuntimeError(f"Server process terminated unexpectedly. Stderr: {''.join(stderr_all)}")

            try:
                line = self._stdout_q.get(timeout=0.5)
                self._stdout_buffer += line
            except queue.Empty:
                pass

            buf = self._stdout_buffer
            if buf:
                # Prefer '{' as JSON start. Only use '[' if no '{' present.
                idx_curly = buf.find("{")
                idx_square = buf.find("[")
                if idx_curly != -1:
                    start_idx = idx_curly
                elif idx_square != -1:
                    start_idx = idx_square
                else:
                    start_idx = -1

                if start_idx != -1:
                    try:
                        obj, idx_local = decoder.raw_decode(buf[start_idx:])
                        consumed_end = start_idx + idx_local
                        prefix = buf[:start_idx]
                        if prefix.strip() and self.debug:
                            print(f"[debug] discarding non-JSON prefix (truncated): {prefix[-400:]!r}")
                        self._stdout_buffer = buf[consumed_end:].lstrip()
                        if self.debug:
                            print(f"[parsed JSON] {obj}")
                        return obj
                    except json.JSONDecodeError:
                        # incomplete JSON, continue waiting
                        pass

            elapsed = time.time() - start
            if elapsed > timeout:
                snippet = self._stdout_buffer[-1500:] if len(self._stdout_buffer) > 0 else "<empty>"
                raise TimeoutError(f"Timeout waiting for server response after {timeout}s. Recent buffer (truncated):\n{snippet}")
            else:
                if int(elapsed) % 10 == 0 and elapsed > 0 and self.debug:
                    print(f"[waiting for response] {int(elapsed)}s elapsed (timeout {timeout}s)")

    def call_tool(self, method, **kwargs):
        if not self.initialized:
            self.start_server()
        request = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": method, "arguments": kwargs},
            "id": self.request_id
        }
        self.request_id += 1
        try:
            print(f"Calling tool: {method} (id={request['id']})")
            self._send_message(request)
            timeout = 600 if method == "forecast" else 30
            response = self._read_response(timeout=timeout)
            if response is None:
                return {"error": "No response from server."}
            if "result" in response:
                return response["result"]
            elif "error" in response:
                return {"error": response["error"]}
            else:
                return {"error": f"Unexpected response format: {response}"}
        except Exception as e:
            return {"error": f"Tool call failed: {str(e)}"}

    def close(self):
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            except Exception:
                pass
            finally:
                self.process = None
                self.initialized = False

def main():
    client = None
    try:
        client = ChronosClient(debug=True)
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)
        sales_file = data_dir / "sales.csv"
        if not sales_file.exists():
            sample_data = """date,sales
2023-01-01,100
2023-01-02,120
2023-01-03,130
2023-01-04,110
2023-01-05,140"""
            with open(sales_file, 'w') as f:
                f.write(sample_data)

        print("1. Loading CSV...")
        load_result = client.call_tool(
            "load_csv",
            data_id="sales",
            file_path=str(sales_file.absolute()),
            date_column="date"
        )
        print("Load CSV result:", json.dumps(load_result, indent=2))
        if "error" in load_result:
            print("Failed to load CSV. Exiting...")
            return

        print("\n2. Listing columns...")
        columns_result = client.call_tool("list_columns", data_id="sales")
        if "error" not in columns_result:
            print("Columns:", json.dumps(columns_result, indent=2))
        else:
            print("Error listing columns:", columns_result.get("error", "Unknown error"))
            return

        print("\n3. Making forecast...")
        forecast_result = client.call_tool(
            "forecast",
            data_id="sales",
            timestamp_column="date",
            target_column="sales",
            prediction_length=7,
            model_name="amazon/chronos-t5-tiny",
            device="cpu"
        )

        if "error" not in forecast_result:
            print("Forecast successful!")
            print("Forecast samples:", json.dumps(forecast_result.get("forecast", [])[:3], indent=2))
        else:
            print("Forecast failed:", forecast_result.get("error", "Unknown error"))

    except Exception as e:
        print(f"Error: {str(e)}")
    finally:
        if client:
            client.close()

if __name__ == "__main__":
    print("Starting Chronos Time Series Forecasting Client")
    print("=" * 50)
    main()
