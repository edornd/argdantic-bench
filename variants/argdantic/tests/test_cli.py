import subprocess
import sys
from pathlib import Path


def test_the_script_is_installed() -> None:
    script = Path(sys.executable).parent / "lab-argdantic"

    result = subprocess.run([script, "--help"], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert "usage: lab" in result.stdout
