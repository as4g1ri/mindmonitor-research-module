"""Build dated, participant-level PHQ-9 research examples from diary exports.

Usage: python3 research/prepare.py diary.csv phq9.csv examples.csv
No raw comments or event tags are read or exported.
"""

import csv
import sys
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

FEATURES = tuple(f"{name}_{stat}" for name in ("mood", "energy", "tension") for stat in ("mean", "change", "sd"))
ITEMS = tuple(f"item_{i}" for i in range(1, 10))
MIN_MOOD_DAYS = 8
MIN_MOOD_HALF_DAYS = 3
MIN_OPTIONAL_DAYS = 3


def read_csv(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(f"Timestamp needs UTC offset: {value}")
    return result


def rating(value, required=False):
    if value == "" and not required:
        return None
    number = int(value)
    if not 1 <= number <= 5:
        raise ValueError(f"Diary rating outside 1..5: {value}")
    return number


def parse_diary(rows):
    by_person = defaultdict(list)
    for row in rows:
        person = row["participant_id"].strip()
        if not person:
            raise ValueError("Empty participant_id in diary")
        occurred = timestamp(row["occurred_at"])
        created = timestamp(row["created_at"])
        updated = timestamp(row["updated_at"]) if row.get("updated_at") else created
        tz = ZoneInfo(row["timezone"]) if row.get("timezone") else occurred.tzinfo
        by_person[person].append({
            "day": occurred.astimezone(tz).date(),
            "created": created,
            "updated": updated,
            "mood": rating(row["mood"], required=True),
            "energy": rating(row["energy"]),
            "tension": rating(row["tension"]),
        })
    return by_person


def daily_values(records, start, end, field):
    by_day = defaultdict(list)
    for record in records:
        if start <= record["day"] <= end and record[field] is not None:
            by_day[record["day"]].append(record[field])
    return {day: mean(values) for day, values in by_day.items()}


def field_features(values, start):
    ordered = list(values.values())
    first = [value for day, value in values.items() if day < start + timedelta(days=7)]
    second = [value for day, value in values.items() if day >= start + timedelta(days=7)]
    enough = len(ordered) >= MIN_OPTIONAL_DAYS
    return (
        mean(ordered) if enough else None,
        mean(second) - mean(first) if len(first) >= 3 and len(second) >= 3 else None,
        pstdev(ordered) if enough else None,
    )


def build_examples(diary_rows, phq_rows):
    diary = parse_diary(diary_rows)
    versions = {row["instrument_id"].strip() for row in phq_rows}
    if len(versions) != 1 or not next(iter(versions), ""):
        raise ValueError("All outcomes must use one nonempty instrument_id")
    examples, skipped, seen = [], 0, set()
    for row in phq_rows:
        person = row["participant_id"].strip()
        assessed = date.fromisoformat(row["assessment_date"])
        if not person or (person, assessed) in seen:
            raise ValueError("Empty or duplicate participant/date in PHQ-9 outcomes")
        seen.add((person, assessed))
        scores = [int(row[item]) for item in ITEMS]
        if any(score < 0 or score > 3 for score in scores):
            raise ValueError("PHQ-9 item outside 0..3")
        anchor = assessed - timedelta(days=14)
        start = anchor - timedelta(days=13)
        # A record entered or edited after the prediction day cannot be a predictor.
        cutoff = datetime.combine(anchor + timedelta(days=1), time.min, tzinfo=ZoneInfo(row["timezone"]))
        available = [record for record in diary[person] if record["created"] < cutoff and record["updated"] < cutoff]
        mood = daily_values(available, start, anchor, "mood")
        first_mood = sum(day < start + timedelta(days=7) for day in mood)
        if len(mood) < MIN_MOOD_DAYS or first_mood < MIN_MOOD_HALF_DAYS or len(mood) - first_mood < MIN_MOOD_HALF_DAYS:
            skipped += 1
            continue
        result = {"participant_id": person, "window_start": start.isoformat(), "anchor_date": anchor.isoformat(), "assessment_date": assessed.isoformat(), "instrument_id": row["instrument_id"], "phq9_total": sum(scores), "target_phq9_ge_10": int(sum(scores) >= 10)}
        for field in ("mood", "energy", "tension"):
            values = daily_values(available, start, anchor, field)
            result[f"{field}_days"] = len(values)
            for name, value in zip((f"{field}_mean", f"{field}_change", f"{field}_sd"), field_features(values, start)):
                result[name] = value
        prior = daily_values(available, anchor - timedelta(days=20), anchor - timedelta(days=7), "mood")
        recent = daily_values(available, anchor - timedelta(days=6), anchor, "mood")
        result["existing_heuristic_alert"] = int(mean(recent.values()) - mean(prior.values()) <= -0.6) if len(prior) >= 6 and len(recent) >= 4 else None
        examples.append(result)
    return examples, skipped


def main(argv):
    if len(argv) != 4:
        raise SystemExit(__doc__)
    diary = read_csv(argv[1], ("participant_id", "occurred_at", "created_at", "updated_at", "mood", "energy", "tension"))
    phq = read_csv(argv[2], ("participant_id", "assessment_date", "timezone", "instrument_id", *ITEMS))
    examples, skipped = build_examples(diary, phq)
    columns = ("participant_id", "window_start", "anchor_date", "assessment_date", "instrument_id", "phq9_total", "target_phq9_ge_10", *FEATURES, "mood_days", "energy_days", "tension_days", "existing_heuristic_alert")
    with Path(argv[3]).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(examples)
    print(f"Created {len(examples)} examples; skipped {skipped} without enough mood days")


if __name__ == "__main__":
    main(sys.argv)
