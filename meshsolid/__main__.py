import sys

if len(sys.argv) > 1 and sys.argv[1] == "merge":
    from .merge_scans import main as merge_main
    sys.exit(merge_main(sys.argv[2:]))

from .cli import main
sys.exit(main())
