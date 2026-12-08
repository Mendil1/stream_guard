@echo off
setlocal
set "SSLKEYLOGFILE="
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"
set "STREAMGUARD_DATA_DIR=%PROJECT_ROOT%sample_data"

if not exist "%PYTHON%" (
    echo Project virtual environment not found. Follow the setup instructions in README.md.
    exit /b 1
)

call :run_step streamguard_report.py
if errorlevel 1 exit /b 1
call :run_step streamguard_features.py
if errorlevel 1 exit /b 1
call :run_step streamguard_detect.py
if errorlevel 1 exit /b 1
call :run_step streamguard_model.py
if errorlevel 1 exit /b 1
call :run_step streamguard_evaluate.py
if errorlevel 1 exit /b 1

echo Starting the synthetic-data dashboard. Press Ctrl+C in this window to stop it.
pushd "%PROJECT_ROOT%"
"%PYTHON%" -m streamlit run streamguard_app.py --server.address 127.0.0.1
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%

:run_step
echo.
echo ==== %~1 (synthetic sample) ====
pushd "%PROJECT_ROOT%"
"%PYTHON%" "%~1" --data-dir "%PROJECT_ROOT%sample_data"
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" exit /b %EXIT_CODE%
exit /b 0
