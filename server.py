"""
server.py — Uvicorn Server Entry Point

Start the FastAPI server:
    python server.py                    # development (auto-reload)
    python server.py --prod             # production (4 workers)
    python server.py --host 0.0.0.0 --port 8080
"""

from __future__ import annotations
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Research Engine API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--prod", action="store_true", help="Production mode (no reload, 4 workers)")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers (prod only)")
    args = parser.parse_args()

    import uvicorn

    if args.prod:
        uvicorn.run(
            "api.app:app",
            host=args.host,
            port=args.port,
            workers=args.workers or 4,
            log_level="info",
            access_log=True,
        )
    else:
        print(f"\n🚀 Starting Research Engine API (dev mode)")
        print(f"   http://{args.host}:{args.port}")
        print(f"   Docs: http://{args.host}:{args.port}/docs\n")
        uvicorn.run(
            "api.app:app",
            host=args.host,
            port=args.port,
            reload=True,
            reload_dirs=[".", "api", "agents", "tools"],
            log_level="debug",
        )


if __name__ == "__main__":
    main()
