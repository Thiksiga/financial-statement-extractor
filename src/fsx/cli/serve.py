"""`fsx-service`: run the classifier API with uvicorn (settings come from CLASSIFIER_* environment variables)."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fsx-service", description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=1, help="uvicorn processes (keep 1 with the in-process hf backend)")
    args = ap.parse_args(argv)
    import uvicorn
    uvicorn.run("fsx.service.api:app", host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()
