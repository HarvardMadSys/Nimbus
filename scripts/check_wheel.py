"""Build the wheel and test it in a clean environment.

Check that the wheel excludes tests and examples and has no required dependencies.
Run a short workload through Delivery and Lease, then install each extra and
check its imports. The server extra also runs both commands with --help.
An optional directory keeps a copy of the verified wheel.

    uv run --locked python scripts/check_wheel.py [directory]
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Imports every module of the installed library but calibration and the server,
# which need their extras, and prints where it came from.
PROBE = """
import asyncio, importlib, pkgutil, sys
from pathlib import Path
import llm_nimbus
for module in pkgutil.iter_modules(llm_nimbus.__path__):
    if module.name not in ("calibrate", "server"):
        importlib.import_module("llm_nimbus." + module.name)
profile = llm_nimbus.Profile.read(Path(sys.argv[1]))
served = llm_nimbus.ModeledEngine(profile, "certified_commit", [(0.0, "r0", 512, 4)]).run()
assert "r0" in served

async def check_lease():
    nimbus = llm_nimbus.Nimbus(profile, "certified_commit", loop=asyncio.get_running_loop())
    async with nimbus.lease("r1", 512) as lease:
        lease.tokens(2)
    nimbus.close()
    assert lease.summary is not None

asyncio.run(check_lease())
print(llm_nimbus.__version__, llm_nimbus.__file__)
"""


def run(*args: str, cwd: Path) -> str:
    done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode:
        sys.exit(f"{' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        # A clean copy, so the build neither reuses nor leaves files in the checkout.
        source = work / "source"
        # Include tests and examples so the check catches accidental packaging.
        for directory in ("llm_nimbus", "tests", "examples"):
            shutil.copytree(
                ROOT / directory,
                source / directory,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        # With the files the metadata may name, where the repository has them.
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            if (ROOT / name).is_file():
                shutil.copy(ROOT / name, source)
        run("uv", "build", "--wheel", "--out-dir", str(work / "dist"), cwd=source)
        (wheel,) = (work / "dist").glob("llm_nimbus-*.whl")
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            (metadata,) = [n for n in names if n.endswith(".dist-info/METADATA")]
            requires = [
                line
                for line in archive.read(metadata).decode().splitlines()
                if line.startswith("Requires-Dist:") and "extra ==" not in line
            ]
        info_dir = metadata.removesuffix("METADATA")
        stray = [
            name
            for name in names
            if not name.startswith(("llm_nimbus/", info_dir))
            or "/tests/" in name
            or "/examples/" in name
        ]
        if stray or requires or "llm_nimbus/py.typed" not in names:
            sys.exit(f"the wheel holds {stray}, requires {requires}, of {names}")
        run(
            "uv",
            "venv",
            "--quiet",
            "--python",
            sys.executable,
            str(work / "venv"),
            cwd=work,
        )
        bin_dir = "Scripts" if os.name == "nt" else "bin"
        python = str(work / "venv" / bin_dir / "python")
        run("uv", "pip", "install", "--quiet", "--python", python, str(wheel), cwd=work)
        # The suites' small profile, written from the checkout: the wheel holds
        # no tests and no profiles.
        fixture = "from tests.fixtures import PROFILE; print(PROFILE.to_json())"
        profile = work / "profile.json"
        profile.write_text(run(sys.executable, "-c", fixture, cwd=ROOT))
        version, path = run(python, "-I", "-c", PROBE, str(profile), cwd=work).split()
        if Path(path).resolve().is_relative_to(ROOT):
            sys.exit(f"the import found the checkout, {path}, not the wheel")
        extra = f"{wheel}[client]"
        run("uv", "pip", "install", "--quiet", "--python", python, extra, cwd=work)
        probe = (
            "import importlib.util as u; "
            "from llm_nimbus.manager.client import ManagerClient, lease_connection; "
            "assert not any(u.find_spec(n) for n in ('numpy','transformers','fastapi'))"
        )
        run(python, "-I", "-c", probe, cwd=work)
        extra = f"{wheel}[sglang]"
        run("uv", "pip", "install", "--quiet", "--python", python, extra, cwd=work)
        parts = "import llm_nimbus.engines.sglang, llm_nimbus.engines.sglang_events"
        run(python, "-I", "-c", parts, cwd=work)
        extra = f"{wheel}[calibrate]"
        run("uv", "pip", "install", "--quiet", "--python", python, extra, cwd=work)
        run(python, "-I", "-c", "import llm_nimbus.calibrate", cwd=work)
        extra = f"{wheel}[server]"
        run("uv", "pip", "install", "--quiet", "--python", python, extra, cwd=work)
        for command in ("llm_nimbus.server", "llm_nimbus.server.calibrate"):
            usage = run(python, "-I", "-m", command, "--help", cwd=work)
            if f"python -m {command}" not in usage:
                sys.exit(f"python -m {command} --help printed:\n{usage}")
        extra = f"{wheel}[manager]"
        run("uv", "pip", "install", "--quiet", "--python", python, extra, cwd=work)
        run(python, "-I", "-m", "llm_nimbus.manager", "--help", cwd=work)
        if len(sys.argv) > 1:
            kept = Path(sys.argv[1]).resolve()
            kept.mkdir(parents=True, exist_ok=True)
            shutil.copy(wheel, kept)
        print(f"{wheel.name}: {len(names)} files, no dependencies, {version}")
        print(f"installed: {path}")
        print("with the sglang extra: SGLang's parts import")
        print("with the calibrate extra: calibration imports")
        print("with the server extra: the server and its calibration command start")


if __name__ == "__main__":
    main()
