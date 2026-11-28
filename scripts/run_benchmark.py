"""Reproduce results/ from scratch: python scripts/run_benchmark.py [--quick]"""
import sys

from phenorank.cli import main

if __name__ == "__main__":
    sys.exit(main(["benchmark", *sys.argv[1:]]))
