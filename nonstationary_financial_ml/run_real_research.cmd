@echo off
cd /d "%~dp0"
uv --directory .. sync --locked --dev
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe -m pytest -q
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\prepare_data.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\build_features.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\train_models.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\evaluate_models.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\analyze_drift.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\generate_report.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\export_signal.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\verify_notebooks.py
if errorlevel 1 exit /b %errorlevel%
..\.venv\Scripts\python.exe scripts\verify_artifacts.py --require-notebooks
if errorlevel 1 exit /b %errorlevel%
echo Completed real historical research. See outputs\research_report.md.
