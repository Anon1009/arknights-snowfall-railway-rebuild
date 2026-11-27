"""Entry point for the standalone Windows application."""

import os
import sys
from pathlib import Path


def asset_path(name: str) -> Path:
    bundled = Path(__file__).resolve().with_name(name)
    external = os.environ.get("ARKNIGHTS_REBUILD_ASSETS")
    if external:
        asset = Path(external).expanduser().resolve() / name
        if asset.is_file():
            return asset
    if bundled.is_file():
        return bundled
    return bundled.parent.parent / "assets" / name


def main():
    if sys.argv[1:2] == ["--worker"]:
        del sys.argv[1]
        if len(sys.argv) == 1 or sys.argv[1].startswith("--"):
            sys.argv.insert(1, str(asset_path("rebuild_example.json")))
        from rebuild_planner import main as run_worker

        run_worker()
    else:
        from rebuild_overlay import main as run_overlay

        run_overlay()


if __name__ == "__main__":
    main()
