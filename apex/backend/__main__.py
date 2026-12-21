from __future__ import annotations

import argparse

import uvicorn

from apex.backend.app import create_app
from apex.logging_setup import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX dashboard server (local use)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    configure_logging()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_config=None)


if __name__ == "__main__":
    main()
