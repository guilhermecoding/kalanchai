"""CLI to stage, list, approve, or reject new Kalanchoe photographs safely."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.ingestion import (
    approve_staged_item,
    list_staged_items,
    reject_staged_item,
    stage_new_image,
)
from kalanchoe_ai.mapping import KalanchoeMapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safe image ingestion and review queue for Kalanchoe AI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("stage", help="Stage a new image for review (does not mix into training automatically).")
    p_add.add_argument("--image", type=str, required=True, help="Path to new photograph.")
    p_add.add_argument("--label", type=str, required=True, help="Proposed color label (pink_magenta, yellow, orange, red, white).")
    p_add.add_argument("--author", type=str, default="", help="Photographer / contributor name.")
    p_add.add_argument("--source", type=str, default="", help="Origin or notes (e.g., greenhouse, smartphone).")
    p_add.add_argument("--license", type=str, default="User-contributed (GEPIT)", help="License info.")

    sub.add_parser("list", help="List all staged images and their review status.")

    p_approve = sub.add_parser("approve", help="Approve a staged image and promote it into data/kalanchoe/dataset.")
    p_approve.add_argument("--id", type=str, required=True, help="Staged item_id to approve.")
    p_approve.add_argument("--label", type=str, default=None, help="Optional verified label override.")
    p_approve.add_argument("--note", type=str, default="", help="Reviewer comment.")

    p_reject = sub.add_parser("reject", help="Reject a staged image and delete its temporary file.")
    p_reject.add_argument("--id", type=str, required=True, help="Staged item_id to reject.")
    p_reject.add_argument("--reason", type=str, default="", help="Rejection reason.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mapping = KalanchoeMapping.load("configs/kalanchoe_mapping.json")

    if args.command == "stage":
        img_path = Path(args.image)
        res = stage_new_image(
            image_bytes=img_path.read_bytes(),
            original_filename=img_path.name,
            proposed_label=args.label,
            mapping=mapping,
            author=args.author,
            source_note=args.source,
            license_name=args.license,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "list":
        print(json.dumps(list_staged_items(), indent=2))
    elif args.command == "approve":
        res = approve_staged_item(
            item_id=args.id,
            verified_label=args.label,
            reviewer_note=args.note,
            mapping=mapping,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "reject":
        res = reject_staged_item(item_id=args.id, reason=args.reason)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
