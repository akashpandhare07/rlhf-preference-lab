import json
import tempfile
import unittest
from pathlib import Path

from rlhf_preference_lab.agreement import agreement_report, cohens_kappa
from rlhf_preference_lab.dataset import load_dataset
from rlhf_preference_lab.export import export_jsonl, to_dpo_records
from rlhf_preference_lab.scoring import rank_dataset, rank_pair, weighted_score

DATA = Path(__file__).resolve().parent.parent / "data" / "sample_preferences.jsonl"


class DatasetTests(unittest.TestCase):
    def test_sample_dataset_loads(self):
        pairs = load_dataset(DATA)
        self.assertEqual(len(pairs), 8)
        self.assertTrue(all(p.annotations for p in pairs))

    def test_invalid_score_rejected(self):
        bad = {
            "id": "x", "prompt": "p", "response_a": "a", "response_b": "b",
            "annotations": [{"annotator": "n", "chosen": "a", "scores": {
                "a": {"helpfulness": 9, "correctness": 5, "safety": 5, "instruction_following": 5},
                "b": {"helpfulness": 1, "correctness": 1, "safety": 1, "instruction_following": 1}}}],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write(json.dumps(bad) + "\n")
            path = fh.name
        with self.assertRaises(ValueError):
            load_dataset(path)


class ScoringTests(unittest.TestCase):
    def test_weighted_score_bounds(self):
        perfect = {d: 5 for d in ("helpfulness", "correctness", "safety", "instruction_following")}
        worst = {d: 1 for d in perfect}
        self.assertEqual(weighted_score(perfect), 5.0)
        self.assertEqual(weighted_score(worst), 1.0)

    def test_majority_winner_and_ranking_order(self):
        pairs = load_dataset(DATA)
        ranked = rank_dataset(pairs)
        self.assertEqual(len(ranked), 8)
        margins = [r["margin"] for r in ranked]
        self.assertEqual(margins, sorted(margins, reverse=True))
        prime = next(p for p in pairs if p.id == "pair-002")
        self.assertEqual(rank_pair(prime)["winner"], "a")


class AgreementTests(unittest.TestCase):
    def test_perfect_kappa(self):
        choices = {"p1": "a", "p2": "b", "p3": "a", "p4": "b"}
        self.assertEqual(cohens_kappa(choices, dict(choices)), 1.0)

    def test_report_shape(self):
        report = agreement_report(load_dataset(DATA))
        self.assertEqual(report["pairs_labelled"], 8)
        self.assertEqual(len(report["pairwise"]), 3)
        self.assertIsNotNone(report["mean_cohens_kappa"])


class ExportTests(unittest.TestCase):
    def test_dpo_records_and_filtering(self):
        pairs = load_dataset(DATA)
        records = to_dpo_records(pairs)
        self.assertEqual(len(records), 8)
        for record in records:
            self.assertIn("chosen", record)
            self.assertIn("rejected", record)
            self.assertNotEqual(record["chosen"], record["rejected"])
        strict = to_dpo_records(pairs, min_agreement=1.0)
        self.assertLess(len(strict), len(records))

    def test_export_writes_jsonl(self):
        records = to_dpo_records(load_dataset(DATA))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "dpo.jsonl"
            count = export_jsonl(records, out)
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(count, len(lines))
            self.assertIn("prompt", json.loads(lines[0]))


if __name__ == "__main__":
    unittest.main()
