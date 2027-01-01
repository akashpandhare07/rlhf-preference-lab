"""Inter-annotator agreement: percent agreement and Cohen's kappa."""
from __future__ import annotations

from itertools import combinations

from .dataset import PreferencePair


def _annotator_choices(pairs: list[PreferencePair]) -> dict[str, dict[str, str]]:
    """Map annotator -> {pair_id: chosen}."""
    choices: dict[str, dict[str, str]] = {}
    for pair in pairs:
        for ann in pair.annotations:
            choices.setdefault(ann.annotator, {})[pair.id] = ann.chosen
    return choices


def cohens_kappa(choices_a: dict[str, str], choices_b: dict[str, str]) -> float:
    """Cohen's kappa between two annotators over their shared pairs."""
    shared = sorted(set(choices_a) & set(choices_b))
    if not shared:
        raise ValueError("Annotators share no labelled pairs")
    n = len(shared)
    observed = sum(1 for pid in shared if choices_a[pid] == choices_b[pid]) / n
    expected = 0.0
    for label in ("a", "b"):
        p_a = sum(1 for pid in shared if choices_a[pid] == label) / n
        p_b = sum(1 for pid in shared if choices_b[pid] == label) / n
        expected += p_a * p_b
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def agreement_report(pairs: list[PreferencePair]) -> dict:
    """Pairwise percent agreement and Cohen's kappa for every annotator pair."""
    choices = _annotator_choices(pairs)
    annotators = sorted(choices)
    rows = []
    for first, second in combinations(annotators, 2):
        shared = sorted(set(choices[first]) & set(choices[second]))
        if not shared:
            continue
        agree = sum(1 for pid in shared if choices[first][pid] == choices[second][pid])
        rows.append(
            {
                "annotators": [first, second],
                "shared_pairs": len(shared),
                "percent_agreement": round(agree / len(shared), 3),
                "cohens_kappa": round(cohens_kappa(choices[first], choices[second]), 3),
            }
        )
    if rows:
        mean_agreement = round(sum(r["percent_agreement"] for r in rows) / len(rows), 3)
        mean_kappa = round(sum(r["cohens_kappa"] for r in rows) / len(rows), 3)
    else:
        mean_agreement = mean_kappa = None
    return {
        "annotators": annotators,
        "pairs_labelled": len(pairs),
        "pairwise": rows,
        "mean_percent_agreement": mean_agreement,
        "mean_cohens_kappa": mean_kappa,
    }
