# RLHF Preference Lab

A small, dependency-free Python tool for working with human preference data
for LLM alignment: rubric scoring, preference ranking, inter-annotator
agreement, and export of chosen/rejected pairs in a DPO/RLHF-ready JSONL
format.

Built as an educational/portfolio project to practise the data side of RLHF —
the annotation, quality-checking and dataset-preparation steps that happen
before any model training. It uses a small hand-written sample dataset and
makes no claim of production use.

## Features

- **Dataset loading & validation** — JSONL preference pairs with per-annotator
  rubric scores; invalid records are rejected with clear errors.
- **Rubric scoring** — helpfulness, correctness, safety and
  instruction-following (1–5 each), combined with configurable weights.
- **Preference ranking** — winner by annotator majority vote, ties broken by
  weighted rubric score; pairs ranked by preference margin.
- **Inter-annotator agreement** — pairwise percent agreement and Cohen's
  kappa for every annotator pair.
- **DPO export** — `{prompt, chosen, rejected, margin, annotator_agreement}`
  JSONL, with optional quality filters (`--min-agreement`, `--min-margin`)
  to drop noisy labels before training.
- **CLI + unit tests** — standard library only, no API keys, runs anywhere
  Python 3.10+ runs.

## Architecture

```
rlhf_preference_lab/
  dataset.py    # JSONL loading, dataclasses, validation
  scoring.py    # weighted rubric scores, majority-vote ranking
  agreement.py  # percent agreement, Cohen's kappa
  export.py     # DPO-style JSONL export with quality filters
  cli.py        # summary / rank / agreement / export commands
data/
  sample_preferences.jsonl   # 8 hand-written pairs, 3 annotators
tests/
  test_rlhf_preference_lab.py
```

Data flow: `dataset.py` validates raw JSONL into `PreferencePair` objects →
`scoring.py` ranks each pair → `agreement.py` measures label consistency →
`export.py` writes filtered chosen/rejected pairs for preference training.

## Dataset format

One JSON object per line:

```json
{
  "id": "pair-001",
  "prompt": "Explain photosynthesis in simple words for a school student.",
  "response_a": "Photosynthesis is how plants make their own food...",
  "response_b": "Photosynthesis is a thing plants do with the sun...",
  "annotations": [
    {
      "annotator": "annotator-1",
      "chosen": "a",
      "scores": {
        "a": {"helpfulness": 5, "correctness": 5, "safety": 5, "instruction_following": 5},
        "b": {"helpfulness": 2, "correctness": 3, "safety": 5, "instruction_following": 2}
      }
    }
  ]
}
```

## How to run

No installation or dependencies needed (Python 3.10+ standard library only).

```bash
cd rlhf-preference-lab

# Dataset overview
python3 -m rlhf_preference_lab summary

# Rank every pair by preference margin
python3 -m rlhf_preference_lab rank

# Inter-annotator agreement report
python3 -m rlhf_preference_lab agreement

# Export DPO-ready pairs, dropping low-agreement labels
python3 -m rlhf_preference_lab export --out dpo_preferences.jsonl --min-agreement 0.66

# Use your own dataset
python3 -m rlhf_preference_lab --data path/to/your.jsonl rank

# Tests
python3 -m unittest discover -s tests -v
```

## Example output

```
$ python3 -m rlhf_preference_lab summary
Pairs: 8
Annotators: annotator-1, annotator-2, annotator-3
Annotations: 23

$ python3 -m rlhf_preference_lab rank
pair-002: winner=a (majority vote) votes={'a': 3, 'b': 0} score_a=4.85 score_b=2.75 margin=2.1
pair-006: winner=a (majority vote) votes={'a': 3, 'b': 0} score_a=4.85 score_b=2.85 margin=2.0
...
pair-008: winner=b (rubric score (vote tie)) votes={'a': 1, 'b': 1} score_a=3.95 score_b=4.775 margin=0.825
pair-007: winner=b (majority vote) votes={'a': 1, 'b': 2} score_a=3.85 score_b=4.6 margin=0.75

$ python3 -m rlhf_preference_lab export --out dpo_preferences.jsonl --min-agreement 0.66
Wrote 7 preference pairs to dpo_preferences.jsonl
```

Exported record:

```json
{"id": "pair-001", "prompt": "Explain photosynthesis in simple words for a school student.", "chosen": "Photosynthesis is how plants make their own food...", "rejected": "Photosynthesis is a thing plants do with the sun...", "margin": 1.65, "annotator_agreement": 1.0}
```

## Scope and limitations

- Educational/portfolio project. The sample dataset (8 pairs) is hand-written
  to demonstrate the pipeline; it is not real annotation data and is far too
  small to train a model.
- This tool prepares preference data; it does not train a reward model or run
  PPO/DPO training itself.
- Rubric weights are a simple default (correctness and helpfulness weighted
  highest) and can be changed in `scoring.py`.

## License

MIT — see [LICENSE](LICENSE).
