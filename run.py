import os
import sys

from marimo._cli.cli import main as marimo_main


def resource_path(rel_path: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel_path)


if __name__ == "__main__":
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, base)
    sys.argv = ["marimo", "run", os.path.join(base, "app.py")]
    sys.exit(marimo_main())
