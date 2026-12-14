"""Check the short paper and all four extensions from a trusted local archive."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CHECKS = [
    ("Short paper and checkpoint checks", "verify_paper.py", "--models"),
    ("Semantic transfer across banks and blocks", "semantic_analysis/robustness.py"),
    ("Recorded delays and ordinary workload mix", "timing_audit/audit_states.py"),
    ("GRU access to past and current probes", "probe_factorial/factorial.py", "verify"),
    ("Paired errors, mixture sensitivity and gate", "extension/irregular.py"),
]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled. Remove -O and PYTHONOPTIMIZE.")
    for i, (label, *command) in enumerate(CHECKS, start=1):
        print(f"\n[{i}/{len(CHECKS)}] {label}", flush=True)
        subprocess.run([sys.executable, "-B", *command], cwd=ROOT, check=True)
    print("\nPASS | Short paper and all four extended analyses verified.")


if __name__ == "__main__":
    main()
