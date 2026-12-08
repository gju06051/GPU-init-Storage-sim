"""Persist Make's effective configuration without invalidating unchanged builds.

The Makefile calls this on every invocation. A changed configuration updates
the prerequisite's mtime, triggering staging and compilation. Each successful
link copies that configuration next to its binary as <binary>.build.json.
"""
import argparse
import json
from pathlib import Path

from .runio import write_json


def write_config(path, settings):
    path = Path(path)
    config = {"schema": 1, "settings": dict(sorted(settings.items()))}
    text = json.dumps(config, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inherit", type=Path, help="start with the settings of the staged headers")
    parser.add_argument("output")
    parser.add_argument("settings", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args()
    settings = {}
    for item in args.settings:
        key, sep, value = item.partition("=")
        if not key or not sep or key in settings:
            parser.error(f"expected a unique KEY=VALUE, got {item!r}")
        settings[key] = value
    if args.inherit:
        settings = {**json.loads(args.inherit.read_text())["settings"], **settings}
    write_config(args.output, settings)


if __name__ == "__main__":
    main()
