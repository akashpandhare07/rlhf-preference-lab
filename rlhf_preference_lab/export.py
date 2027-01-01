"""Export ranked pairs as DPO/RLHF-style preference JSONL."""
from __future__ import annotations

import json
from pathlib import Path

from .dataset import PreferencePair
from .scoring import rank_pair


def to_dpo_records(
    pairs: list[PreferencePair], min_agreement: float = 0.0, min_margin: float = 0.0
) -> list[dict]:
    """Build {prompt, chosen, rejected, ...} records.

    Pairs below the agreement/margin thresholds are skipped, which is how
    noisy labels are usually filtered before preference training.
    """
    records = []
    for pair in pairs:
        ranked = rank_pair(pair)
        if ranked["annotator_agreement"] < min_agreement or ranked["margin"] < min_margin:
            continue
        chosen = pair.response_a if ranked["winner"] == "a" else pair.response_b
        rejected = pair.response_b if ranked["winner"] == "a" else pair.response_a
        records.append(
            {
                "id": pair.id,
                "prompt": pair.prompt,
                "chosen": chosen,
                "rejected": rejected,
                "margin": ranked["margin"],
                "annotator_agreement": ranked["annotator_agreement"],
            }
        )
    return records


def export_jsonl(records: list[dict], out_path: str | Path) -> int:
    with open(out_path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)
