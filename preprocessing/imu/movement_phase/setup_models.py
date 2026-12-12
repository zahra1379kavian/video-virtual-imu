#!/usr/bin/env python3
"""Fetch pinned public author artifacts, outside the tracked source tree."""

import argparse
from pathlib import Path
import subprocess
import urllib.request

if __package__:
    from .published import TCN_COMMIT, TCN_HASHES, VOISARD_COMMIT, sha256
else:
    from published import TCN_COMMIT, TCN_HASHES, VOISARD_COMMIT, sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=("tcn", "voisard"), default=["tcn"])
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if "tcn" in args.methods:
        root = args.output / "romijnders_2022"
        for name, digest in TCN_HASHES.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                url = f"https://raw.githubusercontent.com/rmndrs89/my-gait-events-tcn/{TCN_COMMIT}/models/trained_model/{name}"
                temporary = path.with_name(path.name + ".download")
                urllib.request.urlretrieve(url, temporary)
                if sha256(temporary) != digest:
                    raise ValueError(f"Downloaded artifact hash mismatch: {name}")
                temporary.replace(path)
            if sha256(path) != digest:
                raise ValueError(f"Existing artifact hash mismatch: {name}")
        print(root)
    if "voisard" in args.methods:
        root = args.output / "voisard_ipol"
        subprocess.run(["git", "clone", "https://github.com/CyrilVoisard/ipol_gaitevents.git", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--detach", VOISARD_COMMIT], check=True)
        print(root)


if __name__ == "__main__":
    main()
