"""Console entry point. The standalone skill also imports its sibling modules by name."""

import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mlpipeline_csv import main as csv_main

    return csv_main()
