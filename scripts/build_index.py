"""Build the FAISS index from data/cleaned/knowledge_base.jsonl.

Usage:  python scripts/build_index.py [--force]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.store import build_index  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the retrieval index")
    parser.add_argument("--force", action="store_true", help="rebuild even if present")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    manifest = build_index(force=args.force)
    print("\nIndex manifest:")
    for k, v in manifest.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
