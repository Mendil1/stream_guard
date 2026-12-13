@echo off
setlocal
set "SSLKEYLOGFILE="
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Project virtual environment not found. Follow the setup instructions in README.md.
    exit /b 1
)

if "%~1"=="" goto start_demo
if /i "%~1"=="--refresh" goto refresh_data
echo Usage: run_demo.cmd [--refresh]
exit /b 2

:refresh_data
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
call :run_step streamguard_benchmark.py
if errorlevel 1 exit /b 1
call :run_step streamguard_ablation.py
if errorlevel 1 exit /b 1
call :run_step streamguard_cv.py
if errorlevel 1 exit /b 1
call :run_step streamguard_explain.py
if errorlevel 1 exit /b 1
call :run_step streamguard_forest.py
if errorlevel 1 exit /b 1

:start_demo
if not exist "%PROJECT_ROOT%data\features\account_activity_5min.csv" goto missing_outputs
if not exist "%PROJECT_ROOT%data\reports\anomaly_alerts.csv" goto missing_outputs
if not exist "%PROJECT_ROOT%data\reports\model_scores.csv" goto missing_outputs
if not exist "%PROJECT_ROOT%data\reports\evaluation_summary.json" goto missing_outputs

echo Starting the local dashboard. Press Ctrl+C in this window to stop it.
pushd "%PROJECT_ROOT%"
"%PYTHON%" -m streamlit run streamguard_app.py --server.address 127.0.0.1
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%

:run_step
echo.
echo ==== %~1 ====
pushd "%PROJECT_ROOT%"
"%PYTHON%" "%~1"
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" exit /b %EXIT_CODE%
exit /b 0

:missing_outputs
echo Prepared demo outputs are missing. Run run_demo.cmd --refresh first.
exit /b 1
