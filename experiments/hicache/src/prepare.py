"""Build an isolated pair of manager packages from this checkout."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1] / "llm_nimbus"


def build():
    os.umask(0o077)
    with TemporaryDirectory(dir=ROOT) as tmp:
        for arm in "EF":
            dest = Path(tmp) / arm
            shutil.copytree(
                BASE,
                dest / "llm_nimbus",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            patches = ["observe"] if arm == "E" else ["observe", "tiered"]
            for patch in patches:
                subprocess.run(
                    [
                        "patch",
                        "-s",
                        "-p1",
                        "-i",
                        str(ROOT / "prototype" / f"{patch}.patch"),
                    ],
                    cwd=dest,
                    check=True,
                )
            for filename in ("profile.py", "router.py", "manager/daemon.py"):
                if (dest / "llm_nimbus" / filename).read_bytes() != (
                    BASE / filename
                ).read_bytes():
                    raise ValueError(filename)
        Path(tmp).rename(ROOT / "overlay")
    window = ROOT / "work/window.json"
    if not window.exists():
        window.parent.mkdir(exist_ok=True)
        sample = [
            {
                "i": i,
                "session": i % 2,
                "at_ms": i * 1000,
                "prompt": 8192 + 512 * (i // 2),
                "output": 64,
                "predecessor": i - 2 if i >= 2 else -1,
                "think_ms": 500 if i >= 2 else None,
                "reused": 8192 if i >= 2 else 0,
            }
            for i in range(6)
        ]
        window.write_text(json.dumps(sample))
        print("Wrote six synthetic turns for a functional check.")


if __name__ == "__main__":
    build()
