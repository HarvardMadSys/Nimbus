"""The library's public names: the package exports the documented list, each
named in its README, and its version is the distribution's, which needs no other
package."""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

import llm_nimbus

ROOT = Path(__file__).resolve().parents[2]

PUBLIC = (
    "Arrival",
    "CacheLost",
    "Cancel",
    "Completion",
    "Delivered",
    "Delivery",
    "Dispatch",
    "FirstToken",
    "Lease",
    "Mark",
    "ModeledEngine",
    "Nimbus",
    "POLICIES",
    "Policy",
    "Profile",
    "Provider",
    "RequestState",
    "Router",
    "SLO",
    "SetTimer",
    "Snapshot",
    "Step",
    "StepModel",
    "Summary",
    "Timer",
    "make_policy",
    "slo_outcome",
)


class PublicNames(unittest.TestCase):
    def test_the_package_exports_the_documented_names(self) -> None:
        self.assertEqual(sorted(llm_nimbus.__all__), sorted(PUBLIC))
        self.assertTrue(all(hasattr(llm_nimbus, name) for name in PUBLIC))
        readme = (ROOT / "llm_nimbus" / "README.md").read_text(encoding="utf-8")
        self.assertEqual([n for n in PUBLIC if f"`{n}`" not in readme], [])

    def test_the_version_is_the_distributions(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        project = tomllib.loads(text)["project"]
        self.assertEqual(
            (project["name"], project["version"], project["dependencies"]),
            ("llm-nimbus", llm_nimbus.__version__, []),
        )


if __name__ == "__main__":
    unittest.main()
