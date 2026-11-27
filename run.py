import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--benchmark-path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=project / "results")
    parser.add_argument("--with-figures", action="store_true")
    args = parser.parse_args()

    code = project / "code"
    python = [sys.executable, "-B"]
    research = [*python, code / "research.py", "--output-dir", args.output_dir]
    for flag, value in (("--config", args.config), ("--data-dir", args.data_dir),
                        ("--benchmark-path", args.benchmark_path)):
        if value is not None:
            research.extend([flag, value])
    subprocess.run(research, check=True)
    subprocess.run([*python, code / "validate_results.py", "--results", args.output_dir], check=True)
    if args.with_figures:
        subprocess.run([*python, code / "figures.py", "--results", args.output_dir,
                        "--output", args.output_dir / "figures"], check=True)


if __name__ == "__main__":
    main()
