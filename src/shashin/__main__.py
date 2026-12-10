import sys

from .cli import main

# Guarded: spawn/forkserver workers re-import the main module as __mp_main__,
# and an unguarded call would re-run the whole command in every worker.
if __name__ == "__main__":
    sys.exit(main())
