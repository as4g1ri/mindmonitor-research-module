"""Evaluate research baselines on unseen participants; never deploy its output directly.

Usage: python3 research/evaluate.py examples.csv report.json
Requires the packages in research/requirements.txt.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import FEATURES


def load_examples(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"participant_id", "target_phq9_ge_10", "existing_heuristic_alert", *FEATURES}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError("No eligible examples")
    groups = np.array([row["participant_id"] for row in rows])
    y = np.array([int(row["target_phq9_ge_10"]) for row in rows])
    if not set(y).issubset({0, 1}) or len(set(y)) < 2:
        raise ValueError("Target must contain both 0 and 1")
    x = np.array([[float(row[name]) if row[name] else np.nan for name in FEATURES] for row in rows])
    return rows, groups, y, x


def split_people(groups, y):
    if len(set(groups)) < 15:
        raise ValueError("Need at least 15 participants for a three-way participant split")
    indices = np.arange(len(y))
    for seed in range(1000, 1100):
        outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        development, test = next(outer.split(indices, y, groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1000)
        train_local, validation_local = next(inner.split(development, y[development], groups[development]))
        train, validation = development[train_local], development[validation_local]
        if all(len(set(y[part])) == 2 for part in (train, validation, test)):
            assert not (set(groups[train]) & set(groups[validation]) | set(groups[train]) & set(groups[test]) | set(groups[validation]) & set(groups[test]))
            return train, validation, test, seed
    raise ValueError("Could not make train, validation and test groups with both target classes")


def choose_threshold(y, probability):
    # F2 gives recall more weight; the rule is fixed before looking at test labels.
    best = (-1.0, 0.5)
    for threshold in sorted(set(probability) | {0.5}):
        predicted = probability >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        fn = int(np.sum(~predicted & (y == 1)))
        score = 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0
        if (score, threshold) > best:
            best = (score, threshold)
    return float(best[1])


def performance(y, probability, threshold):
    predicted = probability >= threshold
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    calibration = []
    for low, high in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        mask = (probability >= low) & ((probability <= high) if high == 1 else (probability < high))
        if np.any(mask):
            calibration.append({"range": [float(low), float(high)], "n": int(np.sum(mask)), "mean_predicted": float(np.mean(probability[mask])), "observed_fraction": float(np.mean(y[mask]))})
    return {
        "n": len(y), "threshold": threshold,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "positive_predictive_value": tp / (tp + fp) if tp + fp else None,
        "pr_auc_average_precision": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "calibration_bins": calibration,
    }


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    rows, groups, y, x = load_examples(argv[1])
    train, validation, test, seed = split_people(groups, y)
    heuristic = np.array([row["existing_heuristic_alert"] for row in rows])[test]
    eligible = heuristic != ""
    models = {
        "mood_mean_only": (make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=2000)), [0]),
        "logistic_nine_features": (make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=2000)), list(range(9))),
        "gradient_boosting_nine_features": (make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, learning_rate=0.05, l2_regularization=1, random_state=seed)), list(range(9))),
    }
    results = {}
    primary_probability = None
    primary_threshold = None
    for name, (model, columns) in models.items():
        model.fit(x[np.ix_(train, columns)], y[train])
        validation_probability = model.predict_proba(x[np.ix_(validation, columns)])[:, 1]
        threshold = choose_threshold(y[validation], validation_probability)
        test_probability = model.predict_proba(x[np.ix_(test, columns)])[:, 1]
        results[name] = {"validation": performance(y[validation], validation_probability, threshold), "test": performance(y[test], test_probability, threshold)}
        if np.any(eligible) and len(set(y[test][eligible])) == 2:
            results[name]["test_on_heuristic_subset"] = performance(y[test][eligible], test_probability[eligible], threshold)
        if name == "logistic_nine_features":
            primary_probability, primary_threshold = test_probability, threshold
    if np.any(eligible) and len(set(y[test][eligible])) == 2:
        # The heuristic produces only binary alerts, not calibrated probabilities.
        predicted = heuristic[eligible].astype(int)
        tn, fp, fn, tp = (int(value) for value in confusion_matrix(y[test][eligible], predicted, labels=[0, 1]).ravel())
        results["existing_heuristic"] = {"n": int(np.sum(eligible)), "coverage": float(np.mean(eligible)), "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}, "sensitivity": tp / (tp + fn) if tp + fn else None, "specificity": tn / (tn + fp) if tn + fp else None, "positive_predictive_value": tp / (tp + fp) if tp + fp else None}
    else:
        results["existing_heuristic"] = {"n": int(np.sum(eligible)), "coverage": float(np.mean(eligible)), "note": "Insufficient eligible test examples of both classes"}
    primary_predicted = primary_probability >= primary_threshold
    error_analysis = {}
    for name, mask in (("false_alerts", primary_predicted & (y[test] == 0)), ("missed_cases", ~primary_predicted & (y[test] == 1))):
        subset = x[test][mask]
        summary = {"n": len(subset)}
        if len(subset) >= 5:
            summary["feature_means"] = {feature: float(np.mean(values)) if len(values := subset[:, index][~np.isnan(subset[:, index])]) else None for index, feature in enumerate(FEATURES)}
            summary["missing_fraction"] = {feature: float(np.mean(np.isnan(subset[:, index]))) for index, feature in enumerate(FEATURES)}
        error_analysis[name] = summary
    report = {
        "target": "PHQ-9 total >= 10 at assessment 14 days after anchor; screening outcome, not diagnosis",
        "split_seed": seed,
        "participants": {name: len(set(groups[part])) for name, part in (("train", train), ("validation", validation), ("test", test))},
        "examples": {name: len(part) for name, part in (("train", train), ("validation", validation), ("test", test))},
        "prevalence": {name: float(np.mean(y[part])) for name, part in (("train", train), ("validation", validation), ("test", test))},
        "threshold_rule": "Maximize F2 on participant-disjoint validation data; never on test data",
        "primary_model": "logistic_nine_features",
        "results": results,
        "error_analysis_primary_model": error_analysis,
    }
    Path(argv[2]).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {argv[2]}; {report['participants']}")


if __name__ == "__main__":
    main(sys.argv)
