@echo off
REM MeshSolid tests. Engine exit codes, kept in step with outcome.py and test_addin.py:
REM 0 pass, 2 bad options, 3 gate rejected, 4 builder failed, 5 crash, 6 run cap.
python -m pytest -q %*
exit /b %ERRORLEVEL%
