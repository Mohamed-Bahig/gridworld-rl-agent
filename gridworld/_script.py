import sys
from pathlib import Path


def script_package():
    # Direct script execution needs the project root on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    return 'gridworld'
