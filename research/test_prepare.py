import unittest
from datetime import date, datetime, timedelta, timezone

from prepare import FEATURES, build_examples


def outcome(assessment="2026-11-15", score=10):
    values = {f"item_{i}": "0" for i in range(1, 10)}
    values["item_1"] = "3"
    values["item_2"] = "3"
    values["item_3"] = "3"
    values["item_4"] = str(score - 9)
    return {"participant_id": "p1", "assessment_date": assessment, "timezone": "Europe/Moscow", "instrument_id": "phq9-ru-approved-v1", **values}


def diary(days_ago, mood, energy="", tension="", created_days_later=0):
    anchor = date(2026, 11, 1)
    day = anchor - timedelta(days=days_ago)
    occurred = datetime(day.year, day.month, day.day, 12, tzinfo=timezone(timedelta(hours=3)))
    created = occurred + timedelta(days=created_days_later)
    return {"participant_id": "p1", "occurred_at": occurred.isoformat(), "created_at": created.isoformat(), "updated_at": "", "timezone": "Europe/Moscow", "mood": str(mood), "energy": str(energy), "tension": str(tension)}


class PreparationTests(unittest.TestCase):
    def test_nine_features_and_future_outcome(self):
        records = [diary(i, 2 if i < 7 else 4, 3, 4) for i in range(14)]
        examples, skipped = build_examples(records, [outcome()])
        self.assertEqual(skipped, 0)
        sample = examples[0]
        self.assertEqual(len(FEATURES), 9)
        self.assertEqual(sample["anchor_date"], "2026-11-01")
        self.assertEqual(sample["assessment_date"], "2026-11-15")
        self.assertEqual(sample["target_phq9_ge_10"], 1)
        self.assertEqual(sample["mood_change"], -2)
        self.assertEqual(sample["mood_mean"], 3)
        self.assertEqual(sample["mood_sd"], 1)

    def test_same_day_is_averaged_and_late_edit_is_excluded(self):
        records = [diary(i, 3) for i in range(14)]
        records.append(diary(0, 5))
        records.append(diary(1, 1, created_days_later=3))
        examples, _ = build_examples(records, [outcome()])
        self.assertEqual(examples[0]["mood_days"], 14)
        self.assertEqual(examples[0]["mood_mean"], (13 * 3 + 4) / 14)

    def test_missing_optional_scores_do_not_become_zero(self):
        records = [diary(i, 3) for i in range(14)]
        examples, _ = build_examples(records, [outcome()])
        self.assertIsNone(examples[0]["energy_mean"])
        self.assertIsNone(examples[0]["tension_change"])

    def test_threshold_and_existing_heuristic_coverage(self):
        records = [diary(i, 2 if i < 7 else 4) for i in range(21)]
        examples, _ = build_examples(records, [outcome(score=9)])
        self.assertEqual(examples[0]["target_phq9_ge_10"], 0)
        self.assertEqual(examples[0]["existing_heuristic_alert"], 1)


if __name__ == "__main__":
    unittest.main()
