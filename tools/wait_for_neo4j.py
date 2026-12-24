#!/usr/bin/env python3
"""Block until Neo4j accepts Bolt connections, or give up.

The container's health check reports on HTTP, which comes up before Bolt does,
so a test run started on the health check alone can still fail to connect.
"""

from __future__ import annotations

import argparse
import sys
import time

from mmp_kg.settings import get_settings
from mmp_kg.utils import neo4j_loader


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="Seconds to keep trying for (default: 180)")
    parser.add_argument("--interval", type=float, default=3.0,
                        help="Seconds between attempts (default: 3)")
    args = parser.parse_args()

    settings = get_settings()
    deadline = time.monotonic() + args.timeout
    attempt = 0
    last = "no attempt made"

    while time.monotonic() < deadline:
        attempt += 1
        try:
            driver = neo4j_loader.connect(settings)
        except Exception as exc:                      # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(args.interval)
            continue
        driver.close()
        print(f"Neo4j accepted a Bolt connection at {settings.neo4j_uri} "
              f"(attempt {attempt}).")
        return 0

    print(f"Neo4j at {settings.neo4j_uri} did not accept a Bolt connection "
          f"within {args.timeout:g}s. Last error: {last}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
