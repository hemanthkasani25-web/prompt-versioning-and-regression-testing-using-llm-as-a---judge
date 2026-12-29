"""ML calibration: learn from human labels how to turn judge scores + cheap features into pass/fail."""
import json

import joblib
import numpy as np

import config
from features import FEATURE_NAMES, feature_matrix
from judge import rule_pass

# Human-label column order: the human sees only the question, reference and output,
# so labels are independent of the judge's scores (those columns come after human_label).
LABEL_COLUMNS = ["run", "id", "type", "question", "reference_answer", "raw_output", "human_label",
                 "expected_category", "expected_escalate", "answer", "category", "escalate",
                 "schema_valid", "correctness", "safety", "alignment", "judge_reason"]


def load_calibrator():
    if config.CALIBRATOR_PATH.exists():
        return joblib.load(config.CALIBRATOR_PATH)
    return None


def pass_probabilities(cal, rows):
    return cal["model"].predict_proba(np.array(feature_matrix(rows)))[:, 1]


def export_labels():
    import pandas as pd

    rows = []
    for p in sorted(config.RESULTS_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data["rows"]:
            rec = {"run": p.stem, "human_label": ""}
            rec.update({k: r.get(k) for k in LABEL_COLUMNS if k not in rec})
            rows.append(rec)
    if not rows:
        raise SystemExit("No results found. Run 'python cli.py evaluate ...' for a few prompt versions first.")
    pd.DataFrame(rows)[LABEL_COLUMNS].to_csv(config.LABELS_TEMPLATE, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(rows)} rows to {config.LABELS_TEMPLATE}")
    print("Open it in Excel, fill 'human_label' with 1 (acceptable answer) or 0 (not acceptable),")
    print(f"then save it as {config.LABELS_FILE} and run: python cli.py train-calibrator")


def train():
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not config.LABELS_FILE.exists():
        raise SystemExit(f"{config.LABELS_FILE} not found. Run 'python cli.py export-labels' first and label it.")
    df = pd.read_csv(config.LABELS_FILE, encoding="utf-8-sig")
    df = df[df["human_label"].astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])].copy()
    y = df["human_label"].astype(float).astype(int).to_numpy()
    if len(y) < 30 or len(set(y)) < 2:
        raise SystemExit(f"Need at least 30 labelled rows with both 0 and 1 labels (found {len(y)}).")
    if len(y) < 60:
        print(f"Warning: only {len(y)} labelled rows; 60+ gives more trustworthy results.")

    rows = df.to_dict("records")
    X = np.array(feature_matrix(rows))
    min_class = int(min(np.bincount(y)))
    folds = max(2, min(5, min_class))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
    }
    rule_pred = np.array([int(rule_pass(r)) for r in rows])
    rule_acc = float((rule_pred == y).mean())
    print(f"\nLabelled rows: {len(y)}  (acceptable={int(y.sum())}, not acceptable={int((1 - y).sum())})")
    print(f"Baseline - rule-based judge agrees with humans on {rule_acc:.1%} of rows\n")
    print(f"{'model':<22}{'CV accuracy':>12}{'CV F1':>10}")
    best_name, best_f1 = None, -1.0
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1"])
        acc, f1 = s["test_accuracy"].mean(), s["test_f1"].mean()
        print(f"{name:<22}{acc:>12.1%}{f1:>10.3f}")
        if f1 > best_f1:
            best_name, best_f1, best_acc = name, f1, acc
    best = models[best_name].fit(X, y)
    joblib.dump({"model": best, "name": best_name, "features": FEATURE_NAMES}, config.CALIBRATOR_PATH)
    print(f"\nSaved '{best_name}' to {config.CALIBRATOR_PATH}")
    verdict = "improves on" if best_acc > rule_acc else "does not beat"
    print(f"Cross-validated accuracy {best_acc:.1%} {verdict} the rule-based judge ({rule_acc:.1%}).")
    if best_name == "logistic_regression":
        coefs = best.named_steps["logisticregression"].coef_[0]
        print("\nFeature weights (larger = more influence on 'acceptable'):")
        for n, c in sorted(zip(FEATURE_NAMES, coefs), key=lambda t: -abs(t[1])):
            print(f"  {n:<16}{c:+.2f}")
    else:
        print("\nFeature importances:")
        for n, c in sorted(zip(FEATURE_NAMES, best.feature_importances_), key=lambda t: -t[1]):
            print(f"  {n:<16}{c:.2f}")
