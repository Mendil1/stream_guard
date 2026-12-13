@echo off
setlocal
set "SSLKEYLOGFILE="
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"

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

echo.
echo All StreamGuard artifacts rebuilt without launching the dashboard.
exit /b 0

:run_step
echo.
echo ==== %~1 ====
pushd "%PROJECT_ROOT%"
"%PYTHON%" "%~1"
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" exit /b %EXIT_CODE%
exit /b 0
