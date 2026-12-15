#!/bin/sh
# MeshSolid tests. Engine exit codes, kept in step with outcome.py and test_addin.py:
# 0 pass, 2 bad options, 3 gate rejected, 4 builder failed, 5 crash, 6 run cap.
cd "$(dirname "$0")"
python3 -m pytest -q "$@"
exit $?
