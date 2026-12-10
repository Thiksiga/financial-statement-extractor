"""`fsx-app`: start the Streamlit web app (bound to localhost unless told otherwise)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def main(argv: list[str] | None = None) -> None:
    extra = list(sys.argv[1:] if argv is None else argv)
    if "--server.address" not in extra:
        extra += ["--server.address", "127.0.0.1"]
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(PAGE), *extra]))


if __name__ == "__main__":
    main()
