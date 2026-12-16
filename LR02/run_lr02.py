"""Run all three student jobs through the upstream MapReduce CLI."""

import argparse
import subprocess
import sys
from pathlib import Path

JOBS = {
    "clean_word_count": "CleanWordCount",
    "long_word_count": "LongWordCount",
    "letter_ratio": "LetterRatio",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/input")
    parser.add_argument("--output", default="data/output/lr02")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reducers", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.reducers) < 1:
        parser.error("workers and reducers must be positive")
    if not list(Path(args.input).glob("*.txt")):
        parser.error("input must contain at least one .txt file")
    for job, name in JOBS.items():
        package = f"src.student_jobs.{job}"
        output = Path(args.output) / job
        subprocess.run(
            [sys.executable, "-m", "src.cli.main", "run",
             "--workers", str(args.workers), "--reducers", str(args.reducers),
             "--input", args.input, "--output", str(output),
             "--job", f"{package}.mapper:{name}Mapper,"
             f"{package}.reducer:{name}Reducer"],
            check=True,
        )
        print(f"{job}: {output / 'part-00000.txt'}", flush=True)


if __name__ == "__main__":
    main()
