"""Launch the new local FastAPI explorer (no Streamlit dependency)."""
from __future__ import annotations

import argparse
import sys

import uvicorn

from milgrau.explorer.app import create_app

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def main() -> int:
    parser = argparse.ArgumentParser(description="MILGRAU local scientific web explorer")
    parser.add_argument("--config", default="config.yaml", help="MILGRAU configuration")
    parser.add_argument("--host", default="127.0.0.1", help="Local bind address")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    args = parser.parse_args()
    if str(args.host).strip().lower() not in _LOOPBACK_HOSTS:
        print(
            f"WARNING: binding MILGRAU Explorer to non-loopback host {args.host!r}; "
            "Explorer has no built-in authentication — protect it behind an authenticating reverse proxy.",
            file=sys.stderr,
        )
    app = create_app(args.config)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
