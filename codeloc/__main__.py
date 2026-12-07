import argparse
import sys
from pathlib import Path

from . import data, evaluate
from .index import load_index
from .retrieve import METHODS, search


def main():
    parser = argparse.ArgumentParser(prog="codeloc")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="clone the repositories and write data/instances.jsonl")
    commands.add_parser("eval", help="run every method on every instance and write results/")
    commands.add_parser("report", help="rebuild the tables and figure from saved results")
    p = commands.add_parser("search", help="rank the code in a git repository for an issue")
    p.add_argument("repo", help="path to a git repository")
    p.add_argument("issue", help="file with the issue text, or - for stdin")
    p.add_argument("--commit", default="HEAD")
    p.add_argument("--method", choices=METHODS, default="hybrid")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--no-tests", action="store_true", help="leave out test files")
    args = parser.parse_args()

    if args.command == "prepare":
        data.prepare()
    elif args.command == "eval":
        evaluate.run()
        evaluate.report()
    elif args.command == "report":
        evaluate.report()
    else:
        issue = sys.stdin.read() if args.issue == "-" else Path(args.issue).read_text()
        chunks = search(load_index(args.repo, args.commit), issue, args.method)
        if args.no_tests:
            chunks = [c for c in chunks if not evaluate.is_test(c.path)]
        for i, c in enumerate(chunks[:args.top], 1):
            print(f"{i:3}  {c.path}:{c.start}-{c.end}  {c.symbol or '(module level)'}")


main()
