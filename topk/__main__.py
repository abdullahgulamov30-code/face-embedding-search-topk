"""Command line entry point: python -m topk ..."""
import argparse
import json
import sys

from . import identify


def _text(value):
    """'-' reads stdin, '@path' reads a file, anything else is used as given."""
    if value is None:
        return None
    if value == "-":
        return sys.stdin.read()
    if value.startswith("@"):
        with open(value[1:], encoding="utf-8", newline="") as fh:
            return fh.read()
    return value


def _json(value):
    return json.loads(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="topk", description='1:N face search over embeddings: top-k and identify')
    parser.add_argument('query', type=_json, help='embedding as a JSON array')
    parser.add_argument('gallery', type=_json, help='JSON array of {id, vector}')
    parser.add_argument('threshold', type=float, nargs="?", default=0.8)
    parser.add_argument('margin', type=float, nargs="?", default=0.05)
    args = parser.parse_args(argv)

    result = identify(args.query, args.gallery, args.threshold, args.margin)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
