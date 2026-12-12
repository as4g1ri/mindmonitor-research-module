"""Train a same-period PHQ-9 screening research model on the public Moodpath CSV.

Usage: python research/train_moodpath.py SOURCE.csv OUTPUT_DIR
The PHQ-9 refers to the same 14 days as the mood observations. This model is
not a future-risk predictor and must not be deployed as one.
"""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("mood_mean", "mood_change", "mood_sd")
SOURCE_DOI = "10.5281/zenodo.3384860"


def parse_score(value):
    if value in ("", "NA"):
        return None
    return int(value)


def build_examples(path):
    people = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            people[row["user_id"]].append(row)
    examples = []
    excluded = defaultdict(int)
    for person, rows in sorted(people.items()):
        phq = [parse_score(rows[0][f"phq{i}"]) for i in range(1, 10)]
        if any(value is None for value in phq):
            excluded["incomplete_phq9"] += 1
            continue
        if any(tuple(row[f"phq{i}"] for i in range(1, 10)) != tuple(rows[0][f"phq{i}"] for i in range(1, 10)) for row in rows):
            raise ValueError(f"Participant {person} has inconsistent PHQ-9 answers")
        # phq.day is (observation time - PHQ-9 time), in days, per source file.
        assessed = datetime.fromisoformat(rows[0]["time"]) - timedelta(days=float(rows[0]["phq.day"]))
        start = datetime.fromisoformat(rows[0]["start.time"])
        if not 14 <= (assessed - start).total_seconds() / 86400 <= 17:
            excluded["assessment_outside_initial_14_to_17_days"] += 1
            continue
        daily = defaultdict(list)
        for row in rows:
            observed = datetime.fromisoformat(row["time"])
            score = parse_score(row["happiness.score"])
            if score is None:
                continue
            # Calendar dates before the PHQ-9 date; no observations after it.
            lag = (assessed.date() - observed.date()).days
            if 1 <= lag <= 14 and observed >= start:
                if not 0 <= score <= 4:
                    raise ValueError("Mood score outside 0..4")
                daily[lag].append(score)
        first = [mean(daily[lag]) for lag in range(14, 7, -1) if daily[lag]]
        second = [mean(daily[lag]) for lag in range(7, 0, -1) if daily[lag]]
        if len(first) < 3 or len(second) < 3 or len(first) + len(second) < 8:
            excluded["insufficient_mood_days"] += 1
            continue
        values = first + second
        examples.append({"participant_id": person, "assessment_date": assessed.date().isoformat(),
                         "phq9_total": sum(phq), "target": int(sum(phq) >= 10),
                         "mood_mean": mean(values), "mood_change": mean(second) - mean(first),
                         "mood_sd": pstdev(values), "mood_days": len(values)})
    return examples, dict(excluded), len(people)


def choose_threshold(y, p):
    candidates = np.r_[0.0, np.unique(p), 1.0]
    scored = []
    for threshold in candidates:
        prediction = p >= threshold
        tp = np.sum(prediction & (y == 1))
        fp = np.sum(prediction & (y == 0))
        fn = np.sum(~prediction & (y == 1))
        f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0
        scored.append((f2, -float(threshold), float(threshold)))
    return max(scored)[2]


def metrics(y, p, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel())
    return {"n": len(y), "positive_n": int(sum(y)), "threshold": float(threshold),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
            "brier": float(brier_score_loss(y, p))}


def train(source, destination):
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    examples, excluded, source_n = build_examples(source)
    if len(examples) < 30 or len(set(row["target"] for row in examples)) < 2:
        raise ValueError("Insufficient eligible participants or target classes")
    y = np.array([row["target"] for row in examples])
    x = np.array([[row[f] for f in FEATURES] for row in examples])
    ids = np.arange(len(examples))
    development, test = train_test_split(ids, test_size=0.2, stratify=y, random_state=42)
    train, validation = train_test_split(development, test_size=0.25, stratify=y[development], random_state=42)
    splits = {"train": train, "validation": validation, "test": test}
    results = {}
    artifacts = {}
    for name, columns in (("mood_mean_only", [0]), ("mood_three_features", [0, 1, 2])):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
        model.fit(x[np.ix_(train, columns)], y[train])
        pv = model.predict_proba(x[np.ix_(validation, columns)])[:, 1]
        threshold = choose_threshold(y[validation], pv)
        pt = model.predict_proba(x[np.ix_(test, columns)])[:, 1]
        results[name] = {"validation": metrics(y[validation], pv, threshold),
                         "test": metrics(y[test], pt, threshold)}
        artifacts[name] = {"pipeline": model, "features": [FEATURES[i] for i in columns],
                           "threshold": threshold, "target_period": "same 14-day period as mood",
                           "source_doi": SOURCE_DOI, "research_only": True}
        joblib.dump(artifacts[name], output / f"{name}.joblib")
    # Fixed heuristic: alert when mean mood in week 2 falls by at least 0.6.
    heuristic = (x[test, 1] <= -0.6).astype(float)
    heuristic_metrics = metrics(y[test], heuristic, 0.5)
    for key in ("average_precision", "roc_auc", "brier"):
        heuristic_metrics.pop(key)
    results["mood_change_heuristic"] = {"test": heuristic_metrics}
    prevalence = float(np.mean(y[train]))
    results["prevalence_baseline"] = {"test": metrics(y[test], np.full(len(test), prevalence), 0.5)}
    report = {"source": f"https://doi.org/{SOURCE_DOI}",
              "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
              "license": "CC BY 4.0", "sklearn_version": sklearn.__version__, "seed": 42,
              "task": "Same-period PHQ-9 >=10 screening association; not a 14-day forecast or diagnosis",
              "source_participants": source_n, "excluded": excluded,
              "eligible_participants": len(examples), "eligible_positive": int(sum(y)),
              "splits": {name: {"n": len(part), "positive_n": int(sum(y[part]))} for name, part in splits.items()},
              "features": list(FEATURES), "mood_scale": "Moodpath 0..4; MindMonitor 1..5 is not validated as equivalent",
              "limitations": ["Only one PHQ-9 per participant; this is not prospective prediction",
                              "Case-enriched sample; observed prevalence is not population prevalence",
                              "No energy or tension ratings matching MindMonitor",
                              "Small held-out test and only four PHQ-9-negative participants",
                              "Model and threshold are not validated for app users or clinical decisions"],
              "results": results}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (output / "examples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*examples[0], "split"])
        writer.writeheader()
        assignment = {int(i): name for name, part in splits.items() for i in part}
        writer.writerows({**row, "split": assignment[i]} for i, row in enumerate(examples))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(train(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=2))
