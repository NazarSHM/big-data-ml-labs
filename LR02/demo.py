"""Sequential local runner for the supplied small UTF-8 test files."""
import argparse
from collections import defaultdict
from importlib import import_module
from pathlib import Path

from run_lr02 import JOBS


def execute(job, name, files, output):
    package = "src.student_jobs." + job
    mapper = getattr(import_module(package + ".mapper"), name + "Mapper")()
    reducer = getattr(import_module(package + ".reducer"), name + "Reducer")()
    groups = defaultdict(list)

    def collect(key, value):
        groups[key].append(value)

    for path in files:
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                mapper.map(line, collect)

    target = output / job / "part-00000.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        def write(key, value):
            stream.write(f"{key}\t{value}\n")

        for key in sorted(groups, key=str):
            reducer.reduce(key, iter(groups[key]), write)
    print(job, len(groups), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/lr02_input"))
    parser.add_argument("--output", type=Path, default=Path("data/lr02_results"))
    args = parser.parse_args()
    inputs = sorted(args.input.glob("*.txt"))
    if not inputs:
        parser.error("No input text files")
    for job, name in JOBS.items():
        execute(job, name, inputs, args.output)
