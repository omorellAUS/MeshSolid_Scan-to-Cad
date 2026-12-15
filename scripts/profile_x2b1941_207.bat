@echo off
setlocal
REM MeshSolid 2.0.7.1 item 0. Profile x2b1941 twice under the 90 minute run cap.
REM Usage: scripts\profile_x2b1941_207.bat C:\scans\x2b1941.stl
REM Run 1 is the engine as it is installed. Run 2 installs fast-simplification, then repeats the same command.
REM Reports and logs are written to results207\ next to the current directory.
REM Exit codes: 0 pass, 2 bad options, 3 gate rejected, 4 builder failed, 5 crash, 6 run cap.
if "%~1"=="" (
  echo Usage: scripts\profile_x2b1941_207.bat PATH_TO_x2b1941.stl
  exit /b 2
)
set SCAN=%~1
set OUT=results207
if not exist "%OUT%" mkdir "%OUT%"
echo RUN 1 of 2 as-is
python -m meshsolid "%SCAN%" -o "%OUT%\x2b1941_as_is.step" --report "%OUT%\x2b1941_as_is.report.json" --impeller on --fillets ladder --accuracy organic --run-cap 5400 > "%OUT%\x2b1941_as_is.log" 2>&1
echo RUN 1 exit %ERRORLEVEL%
echo RUN 2 of 2 with fast-simplification
python -m pip install fast-simplification
python -m meshsolid "%SCAN%" -o "%OUT%\x2b1941_fast.step" --report "%OUT%\x2b1941_fast.report.json" --impeller on --fillets ladder --accuracy organic --run-cap 5400 > "%OUT%\x2b1941_fast.log" 2>&1
echo RUN 2 exit %ERRORLEVEL%
endlocal
