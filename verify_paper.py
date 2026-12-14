"""Run all read-only checks for the manuscript. Use --models only for trusted weights."""
from pathlib import Path
from argparse import ArgumentParser
from subprocess import run
import sys

HERE = Path(__file__).resolve().parent

def check(*args):
    print("\n" + " ".join(args), flush=True)
    run([sys.executable, "-B", *args], cwd=HERE, check=True)

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please run without -O. The archived checks need assertions.")
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="Load trusted local model weights and verify post hoc analysis.")
    args=parser.parse_args()
    check("verify_results.py")
    check("supplementary/verify_semantics.py")
    check("sensitivity/audit.py")
    if args.models:
        check("passive_match/matched.py", "verify")
        check("diagnostics/gate.py")
        check("sensitivity/audit.py", "--benchmark", "benchmark")
    print("\nAll requested manuscript checks passed.")
