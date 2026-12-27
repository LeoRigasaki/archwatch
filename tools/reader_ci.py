"""Run Reader checks in a disposable workspace. Keep failed runs for diagnosis."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_checks(public=False):
    base = ROOT / "build" / "reader-ci"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=base, prefix="run-"))
    try:
        if public:
            # No secrets or gated downloads on pull requests. Model-specific checks that
            # need the Gemma 3 config are only available in the full qualification job.
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-rs", "checks", "--public-reader"],
                cwd=ROOT / "reader",
                check=True,
            )
        else:
            for suite, args in [
                ("popular", ["verify", "--suite", "popular"]),
                ("qualification", ["qualify"]),
            ]:
                subprocess.run(
                    [sys.executable, "tools/reader_candidate.py", *args, "--offline", "--output", str(out / suite)],
                    cwd=ROOT,
                    check=True,
                )
    except BaseException:
        print(f"Failed Reader run retained at {out}", file=sys.stderr)
        raise
    else:
        shutil.rmtree(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="partial checks without gated inputs")
    run_checks(parser.parse_args().public)
