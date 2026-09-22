"""Entry point so the package can be run as ``python -m motion_oracle``."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
