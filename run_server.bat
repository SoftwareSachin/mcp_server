@echo off
REM Chronos MCP Server Launcher for Windows
REM This script launches the Chronos time series forecasting MCP server

REM Set environment variables
set PYTHONUNBUFFERED=1

REM Get the directory where this script is located
set SCRIPT_DIR=%~dp0

REM Change to the script directory
cd /d "%SCRIPT_DIR%"

REM Check if virtual environment exists and activate it
if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment (.venv)...
    call .venv\Scripts\activate.bat
) else if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment (venv)...
    call venv\Scripts\activate.bat
) else (
    echo No virtual environment found, using system Python...
)

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ and try again
    pause
    exit /b 1
)

REM Check if required packages are installed
python -c "import fastmcp" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Required packages not installed
    echo Please run: pip install -r requirements.txt
    pause
    exit /b 1
)

REM Launch the server
echo Starting Chronos MCP Server...
echo Press Ctrl+C to stop the server
python server.py
