"""gdsfactoryplus is dev-only: installing ubcpdk must never pull it in."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_export_has_no_proprietary_packages() -> None:
    out = subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-dev",
            "--all-extras",
            "--no-hashes",
            "--no-emit-project",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert not [x for x in out.splitlines() if x.startswith(("gdsfactoryplus", "gsim"))]


def test_import_ubcpdk_pulls_no_gdsfactoryplus() -> None:
    code = "import sys, ubcpdk; assert 'gdsfactoryplus' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
