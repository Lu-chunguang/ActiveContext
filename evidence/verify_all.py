"""Reproduce the checks supplemental to the extended paper."""
from pathlib import Path
import subprocess
import sys

FOLDER = Path(__file__).resolve().parent
STUDIES = ("calibration", "semantic_history", "representativeness",
           "development", "case_study")


def main():
    if not __debug__:
        raise SystemExit("Re-run without -O to enable numerical checks.")
    for study in STUDIES:
        print("\nChecking", study, flush=True)
        subprocess.run([sys.executable, "-B", str(FOLDER / study / "verify.py")],
                       cwd=FOLDER.parent, check=True)
    print("\nPASS | All five evidence checks completed.")


if __name__ == "__main__":
    main()
