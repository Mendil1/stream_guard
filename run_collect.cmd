@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Project virtual environment not found. Follow the setup instructions in README.md.
    exit /b 1
)

set "DURATION=%~1"
if "%DURATION%"=="" set "DURATION=5400"
set "DATA_DIR=%~2"
if "%DATA_DIR%"=="" set "DATA_DIR=%PROJECT_ROOT%data"

echo Collecting Jetstream events for %DURATION% seconds into "%DATA_DIR%".
echo Each run samples the live firehose from now; run several sessions at
echo different hours over a couple of days to widen the time coverage.
pushd "%PROJECT_ROOT%"
"%PYTHON%" streamguard_ingest.py --data-dir "%DATA_DIR%" --duration-seconds %DURATION%
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
