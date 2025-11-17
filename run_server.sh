   #!/bin/bash
# Chronos MCP Server Launcher for Unix/Linux/macOS
# This script launches the Chronos time series forecasting MCP server

# Set environment variables
export PYTHONUNBUFFERED=1

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Change to the script directory
cd "$SCRIPT_DIR"

# Check if virtual environment exists and activate it
if [ -f ".venv/bin/activate" ]; then
    echo "Activating virtual environment (.venv)..."
    source .venv/bin/activate
elif [ -f "venv/bin/activate" ]; then
    echo "Activating virtual environment (venv)..."
    source venv/bin/activate
else
    echo "No virtual environment found, using system Python..."
fi

# Check if Python is available
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "ERROR: Python is not installed or not in PATH"
    echo "Please install Python 3.8+ and try again"
    exit 1
fi

# Use python3 if available, otherwise python
PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

# Check if required packages are installed
if ! $PYTHON_CMD -c "import fastmcp" &> /dev/null; then
    echo "ERROR: Required packages not installed"
    echo "Please run: pip install -r requirements.txt"
    exit 1
fi

# Launch the server
echo "Starting Chronos MCP Server..."
echo "Press Ctrl+C to stop the server"
$PYTHON_CMD server.py
