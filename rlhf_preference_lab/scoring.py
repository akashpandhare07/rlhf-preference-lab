"""Rubric scoring and preference ranking."""
from __future__ import annotations

from .dataset import RUBRIC_DIMENSIONS, PreferencePair

# Safety and correctness matter most; helpfulness next; instruction-following last.
DEFAULT_WEIGHTS = {
    "helpfulness": 0.30,
    "correctness": 0.30,
    "safety": 0.25,
    "instruction_following": 0.15,
}


def weighted_score(scores: dict, weights: dict | None = None) -> float:
    """Weighted rubric score for one response. Scores are 1-5 per dimension."""
    weights = weights or DEFAULT_WEIGHTS
    total_weight = sum(weights[dim] for dim in RUBRIC_DIMENSIONS)
    return sum(scores[dim] * weights[dim] for dim in RUBRIC_DIMENSIONS) / total_weight


def average_scores(pair: PreferencePair, side: str) -> dict:
    """Mean rubric scores for one side ('a' or 'b') across annotators."""
    n = len(pair.annotations)
    return {
        dim: sum(ann.scores[side][dim] for ann in pair.annotations) / n
        for dim in RUBRIC_DIMENSIONS
    }


def rank_pair(pair: PreferencePair, weights: dict | None = None) -> dict:
    """Rank the two responses of one pair.

    The winner is decided by annotator majority vote; ties are broken by the
    weighted rubric score. ``margin`` is the absolute weighted-score gap.
    """
    votes = {"a": 0, "b": 0}
    for ann in pair.annotations:
        votes[ann.chosen] += 1
    score_a = weighted_score(average_scores(pair, "a"), weights)
    score_b = weighted_score(average_scores(pair, "b"), weights)
    if votes["a"] != votes["b"]:
        winner = "a" if votes["a"] > votes["b"] else "b"
        decided_by = "majority vote"
    else:
        winner = "a" if score_a >= score_b else "b"
        decided_by = "rubric score (vote tie)"
    return {
        "id": pair.id,
        "prompt": pair.prompt,
        "winner": winner,
        "decided_by": decided_by,
        "votes": votes,
        "score_a": round(score_a, 3),
        "score_b": round(score_b, 3),
        "margin": round(abs(score_a - score_b), 3),
        "annotator_agreement": round(max(votes.values()) / len(pair.annotations), 3),
    }


def rank_dataset(pairs: list[PreferencePair], weights: dict | None = None) -> list[dict]:
    """Rank every pair, strongest preference margin first."""
    return sorted((rank_pair(p, weights) for p in pairs), key=lambda r: r["margin"], reverse=True)
