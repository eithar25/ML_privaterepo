#!/usr/bin/env python3
"""Refresh the organized view of the project outputs (one folder per task).

    python organize_outputs.py

Moves the figures and tables that the commands wrote into
outputs/figures/<group>/ and outputs/tables/<group>/, and writes outputs/ORGANIZED_FILES.md,
which says which command produces each file.

Each output ends up with one copy in the project. An identical duplicate is dropped, so running
it twice in a row changes nothing the second time. config.yaml, the models and the splits are
never touched.
"""
import sys

from src.output_layout import organize


def main():
    try:
        organize()
    except FileNotFoundError as exc:
        sys.exit(f"STOPPED: {exc}\nRun this from the project folder that contains main.py and config.yaml.")
    print("\nOpen outputs/ORGANIZED_FILES.md for the list, or the group folders under outputs/figures"
          " and outputs/tables.")


if __name__ == "__main__":
    main()
