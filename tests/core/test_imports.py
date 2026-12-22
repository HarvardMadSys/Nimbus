"""The library imports only the standard library: none of the server's
dependencies, such as fastapi, httpx, numpy, pyzmq, or transformers, and nothing
of the server itself, the package in server/. And it keeps its layers: no module
but the driver reaches for an event loop, a clock, threads, or sockets. Its engine
parts, in the sglang extra, add numpy for the cache mirror and pyzmq and msgspec
for its events, and calibration, in the calibrate extra, numpy and orjson. The
server, in the server extra, imports what that extra lists."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "llm_nimbus"

# Each module an extra holds, with its third-party packages and what of LOOP it
# may import: calibration runs its sweep on an event loop, on the host's clock.
EXTRAS = {
    "calibrate": ({"numpy", "orjson"}, {"asyncio"}),
}
# The server, a package of its own in the server extra, which nothing else in the
# library imports.
SERVER = "server"
# Imports every module of the library but the server and those an
# extra holds, in a fresh interpreter, and prints the top-level packages that
# loaded beyond the standard library and those the interpreter started with.
PROBE = f"""
import importlib, pkgutil, sys
before = set(sys.modules)
import llm_nimbus
for module in pkgutil.iter_modules(llm_nimbus.__path__):
    if module.name not in {sorted({SERVER, *EXTRAS})!r}:
        importlib.import_module("llm_nimbus." + module.name)
loaded = {{name.partition(".")[0] for name in set(sys.modules) - before}}
print(" ".join(sorted(loaded - set(sys.stdlib_module_names) - {{"llm_nimbus"}})))
"""

# What reaches past the decisions: an event loop, the clock, threads, sockets.
LOOP = {"asyncio", "selectors", "signal", "socket", "subprocess", "threading", "time"}
# Each module's layer, by what of LOOP it may import: the driver alone runs on an
# event loop; the delivery layer, the core, and the rest take time as arguments.
LAYERS = {
    "__init__": set(),
    "profile": set(),
    "router": set(),
    "planning": set(),
    "policies": set(),
    "scoring": set(),
    "delivery": set(),
    "engine_model": set(),
    "driver": {"asyncio"},
}


# What the server needs beyond the sglang extra.
SERVER_ONLY = {
    "fastapi",
    "h11",
    "httpx",
    "jinja2",
    "orjson",
    "starlette",
    "transformers",
    "uvicorn",
}
# The distributions whose import names differ from their own.
DISTRIBUTIONS = {"zmq": "pyzmq"}
# Each engine part's third-party packages, and what of LOOP it may import: the
# mirror does no I/O, and its subscriber follows the events on an event loop.
ENGINE_PARTS = {
    "__init__": (set(), set()),
    "sglang": ({"numpy"}, set()),
    "sglang_events": ({"msgspec", "zmq"}, {"asyncio", "time"}),
}
# Imports one module in a fresh interpreter and prints the top-level packages
# that loaded beyond the standard library and those the interpreter started with.
LOADS = """
import importlib, sys
before = set(sys.modules)
importlib.import_module(sys.argv[1])
loaded = {name.partition(".")[0] for name in set(sys.modules) - before}
print(" ".join(sorted(loaded - set(sys.stdlib_module_names) - {"llm_nimbus"})))
"""


def imported(path: Path) -> set[str]:
    """The top-level modules a file imports, anywhere in it, but its own."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.partition(".")[0])
    return names - {"__future__", "llm_nimbus"}


class Imports(unittest.TestCase):
    def test_no_test_modules_in_the_library(self) -> None:
        self.assertEqual(list(LIBRARY.rglob("test_*.py")), [])

    def test_the_library_imports_only_the_standard_library(self) -> None:
        probe = subprocess.run(
            [sys.executable, "-c", PROBE],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.split(), [])

    def test_each_module_keeps_its_layer(self) -> None:
        modules = {path.stem: path for path in LIBRARY.glob("*.py")}
        layers = {name: (set(), loop) for name, loop in LAYERS.items()} | EXTRAS
        self.assertEqual(set(modules), set(layers), "every module has a layer")
        for name, path in modules.items():
            packages, loop = layers[name]
            with self.subTest(module=name):
                names = imported(path)
                self.assertLessEqual(names, set(sys.stdlib_module_names) | packages)
                self.assertLessEqual(names & LOOP, loop)

    def test_no_module_imports_one_an_extra_holds(self) -> None:
        """So the library imports whole without any extra installed: neither a
        module an extra holds nor the server, from the library's modules or its
        engine parts."""
        for path in (*LIBRARY.glob("*.py"), *(LIBRARY / "engines").glob("*.py")):
            if path.stem not in EXTRAS:
                with self.subTest(module=path.stem):
                    source = ast.parse(path.read_text(encoding="utf-8"))
                    for node in ast.walk(source):
                        if isinstance(node, ast.ImportFrom) and node.module:
                            names = {node.module} | {
                                f"{node.module}.{alias.name}" for alias in node.names
                            }
                        elif isinstance(node, ast.Import):
                            names = {alias.name for alias in node.names}
                        else:
                            continue
                        for extra in (*EXTRAS, SERVER, "manager"):
                            self.assertNotIn(f"llm_nimbus.{extra}", names)
                            self.assertFalse(
                                any(n.startswith(f"llm_nimbus.{extra}.") for n in names)
                            )

    def test_each_engine_part_keeps_its_layer(self) -> None:
        parts = {path.stem: path for path in (LIBRARY / "engines").glob("*.py")}
        self.assertEqual(set(parts), set(ENGINE_PARTS), "every part has a layer")
        for name, path in parts.items():
            packages, loop = ENGINE_PARTS[name]
            with self.subTest(part=name):
                names = imported(path)
                self.assertLessEqual(names, set(sys.stdlib_module_names) | packages)
                self.assertLessEqual(names & LOOP, loop)

    def test_each_extra_loads_its_packages_and_not_the_server(self) -> None:
        """Importing the mirror loads numpy; its subscriber, pyzmq and msgspec as
        well, with what they load themselves; calibration, numpy and orjson. None
        loads the rest of the server's dependencies. A case whose packages are
        not installed is skipped."""
        for module, packages in (
            ("llm_nimbus.engines", set()),
            ("llm_nimbus.engines.sglang", {"numpy"}),
            ("llm_nimbus.engines.sglang_events", {"msgspec", "numpy", "zmq"}),
            ("llm_nimbus.calibrate", {"numpy", "orjson"}),
        ):
            with self.subTest(module=module):
                if not all(importlib.util.find_spec(p) for p in packages):
                    self.skipTest(f"{module} needs {sorted(packages)}")
                probe = subprocess.run(
                    [sys.executable, "-c", LOADS, module],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(probe.returncode, 0, probe.stderr)
                loaded = set(probe.stdout.split())
                self.assertLessEqual(packages, loaded)
                self.assertEqual(loaded & (SERVER_ONLY - packages), set())

    def test_the_server_extra_holds_what_the_server_imports(self) -> None:
        """Every third-party package a module of the server imports is in the
        server extra, which also holds the sglang and calibrate extras, since
        the server runs the engine parts and calibration."""
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        extras = {
            name: {re.split(r"[^A-Za-z0-9_.-]", line, maxsplit=1)[0] for line in lines}
            for name, lines in tomllib.loads(text)["project"][
                "optional-dependencies"
            ].items()
        }
        self.assertLessEqual(extras["sglang"] | extras["calibrate"], extras[SERVER])
        needed: set[str] = set()
        for path in (LIBRARY / SERVER).glob("*.py"):
            needed |= imported(path) - set(sys.stdlib_module_names)
        self.assertNotEqual(needed, set())
        self.assertLessEqual(
            {DISTRIBUTIONS.get(name, name) for name in needed}, extras[SERVER]
        )


if __name__ == "__main__":
    unittest.main()
