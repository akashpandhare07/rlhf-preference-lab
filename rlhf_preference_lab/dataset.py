"""Loading and validation of preference-pair datasets (JSONL)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

RUBRIC_DIMENSIONS = ("helpfulness", "correctness", "safety", "instruction_following")


@dataclass
class Annotation:
    annotator: str
    chosen: str  # "a" or "b"
    scores: dict  # {"a": {dimension: 1-5}, "b": {...}}


@dataclass
class PreferencePair:
    id: str
    prompt: str
    response_a: str
    response_b: str
    annotations: list


def _validate_scores(pair_id: str, annotator: str, scores: dict) -> None:
    for side in ("a", "b"):
        if side not in scores:
            raise ValueError(f"{pair_id}/{annotator}: missing scores for response '{side}'")
        for dim in RUBRIC_DIMENSIONS:
            if dim not in scores[side]:
                raise ValueError(f"{pair_id}/{annotator}: missing rubric dimension '{dim}'")
            value = scores[side][dim]
            if not isinstance(value, (int, float)) or not 1 <= value <= 5:
                raise ValueError(
                    f"{pair_id}/{annotator}: score for '{dim}' must be between 1 and 5, got {value!r}"
                )


def load_dataset(path: str | Path) -> list[PreferencePair]:
    """Load a JSONL preference dataset, validating every record."""
    pairs: list[PreferencePair] = []
    seen_ids: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON ({exc})") from exc
            for field in ("id", "prompt", "response_a", "response_b", "annotations"):
                if field not in record:
                    raise ValueError(f"Line {line_no}: missing field '{field}'")
            if record["id"] in seen_ids:
                raise ValueError(f"Line {line_no}: duplicate id '{record['id']}'")
            seen_ids.add(record["id"])
            if not record["annotations"]:
                raise ValueError(f"{record['id']}: at least one annotation is required")
            annotations = []
            for ann in record["annotations"]:
                if ann.get("chosen") not in ("a", "b"):
                    raise ValueError(f"{record['id']}: chosen must be 'a' or 'b'")
                _validate_scores(record["id"], ann.get("annotator", "?"), ann.get("scores", {}))
                annotations.append(
                    Annotation(annotator=ann["annotator"], chosen=ann["chosen"], scores=ann["scores"])
                )
            pairs.append(
                PreferencePair(
                    id=record["id"],
                    prompt=record["prompt"],
                    response_a=record["response_a"],
                    response_b=record["response_b"],
                    annotations=annotations,
                )
            )
    if not pairs:
        raise ValueError("Dataset is empty")
    return pairs
