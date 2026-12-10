"""Predict the size of a new recall from a JSON description.

Usage:
    python predict.py examples/example_recall.json
    python predict.py - < my_recall.json

Exit codes: 0 = scored, 2 = invalid input, 3 = model not built yet.
"""

import json
import sys

from recall.predict import RecallInputError, load_bundle, predict_recall


def main(argv):
    """Read a recall JSON file, score it, and print the result.

    Args:
        argv (list[str]): Command-line arguments (path, or "-" for stdin).

    Returns:
        int: Process exit code.
    """
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        text = sys.stdin.read() if argv[1] == "-" else open(argv[1], encoding="utf-8").read()
        report = json.loads(text)
    except FileNotFoundError:
        print(f"Error: file not found: {argv[1]}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as e:
        print(f"Error: not valid JSON ({e.msg}, line {e.lineno}).", file=sys.stderr)
        return 2
    try:
        bundle = load_bundle()
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 3
    try:
        result = predict_recall(report, bundle)
    except RecallInputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
