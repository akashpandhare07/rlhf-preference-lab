"""Command-line interface: summary / rank / agreement / export."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agreement import agreement_report
from .dataset import load_dataset
from .export import export_jsonl, to_dpo_records
from .scoring import rank_dataset

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "sample_preferences.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rlhf-preference-lab", description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to preference JSONL dataset")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", help="Dataset size and annotator overview")
    sub.add_parser("rank", help="Rank every pair by preference margin")
    sub.add_parser("agreement", help="Inter-annotator agreement report")
    export_parser = sub.add_parser("export", help="Export DPO-style preference JSONL")
    export_parser.add_argument("--out", default="dpo_preferences.jsonl")
    export_parser.add_argument("--min-agreement", type=float, default=0.0)
    export_parser.add_argument("--min-margin", type=float, default=0.0)
    args = parser.parse_args(argv)

    pairs = load_dataset(args.data)

    if args.command == "summary":
        annotators = sorted({ann.annotator for p in pairs for ann in p.annotations})
        print(f"Pairs: {len(pairs)}")
        print(f"Annotators: {', '.join(annotators)}")
        print(f"Annotations: {sum(len(p.annotations) for p in pairs)}")
    elif args.command == "rank":
        for row in rank_dataset(pairs):
            print(
                f"{row['id']}: winner={row['winner']} ({row['decided_by']}) "
                f"votes={row['votes']} score_a={row['score_a']} score_b={row['score_b']} "
                f"margin={row['margin']}"
            )
    elif args.command == "agreement":
        print(json.dumps(agreement_report(pairs), indent=2))
    elif args.command == "export":
        records = to_dpo_records(pairs, args.min_agreement, args.min_margin)
        count = export_jsonl(records, args.out)
        print(f"Wrote {count} preference pairs to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
