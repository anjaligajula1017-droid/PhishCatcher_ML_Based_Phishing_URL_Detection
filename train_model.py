"""Train and compare phishing URL classifiers from a labeled CSV dataset."""
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

from feature_extraction import FEATURE_NAMES, extract_features

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "phishing_data.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

def normalise_label(value):
    """Map common dataset labels to 0=legitimate and 1=phishing."""
    text = str(value).strip().lower()
    phishing_values = {"1", "phishing", "phish", "malicious", "bad", "yes"}
    legitimate_values = {"0", "legitimate", "legit", "benign", "safe", "good", "no"}
    if text in phishing_values:
        return 1
    if text in legitimate_values:
        return 0
    raise ValueError(
        f"Unknown label '{value}'. Use 1/phishing or 0/legitimate."
    )

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Add dataset/phishing_data.csv with columns named url and label."
        )

    data = pd.read_csv(DATA_PATH)
    data.columns = [str(c).strip().lower() for c in data.columns]
    if not {"url", "label"}.issubset(data.columns):
        raise ValueError("CSV must contain columns named 'url' and 'label'.")

    data = data[["url", "label"]].dropna()
    data["url"] = data["url"].astype(str).str.strip()
    data = data[data["url"] != ""].drop_duplicates(subset=["url"])
    data["label"] = data["label"].apply(normalise_label)

    counts = data["label"].value_counts()
    if len(counts) != 2 or counts.min() < 5:
        raise ValueError(
            "Need both classes (0=legitimate, 1=phishing), with at least "
            "5 unique URLs in each class."
        )

    print(f"Loaded {len(data)} unique URLs.")
    print("Class counts (0=legitimate, 1=phishing):")
    print(counts.sort_index())

    feature_rows = [extract_features(url) for url in data["url"]]
    X = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    y = data["label"]

    # Stratified split keeps the class proportions similar in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf", probability=True,
                class_weight="balanced", random_state=42
            ))
        ]),
    }

    results = []
    trained = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision_phishing": precision_score(
                y_test, predictions, pos_label=1, zero_division=0
            ),
            "recall_phishing": recall_score(
                y_test, predictions, pos_label=1, zero_division=0
            ),
            "f1_phishing": f1_score(
                y_test, predictions, pos_label=1, zero_division=0
            ),
        }
        results.append(metrics)
        trained[name] = model
        print(metrics)

    results_df = pd.DataFrame(results).sort_values(
        ["recall_phishing", "f1_phishing", "precision_phishing"],
        ascending=False
    )
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["model"]
    best_model = trained[best_name]
    best_predictions = best_model.predict(X_test)

    report = classification_report(
        y_test, best_predictions,
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    )
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_test, best_predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Legitimate", "Phishing"]
    )
    display.plot(values_format="d")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "label_meaning": {0: "Legitimate", 1: "Phishing"},
    }
    joblib.dump(bundle, MODEL_DIR / "phishing_model.joblib")

    metadata = {
        "best_model": best_name,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "features": FEATURE_NAMES,
        "selection_rule": "Highest phishing recall, then F1 and precision",
        "warning": "Predictions are estimates, not a guarantee of website safety."
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n==============================")
    print(f"Best model: {best_name}")
    print(f"Saved model: {MODEL_DIR / 'phishing_model.joblib'}")
    print(f"Reports saved in: {REPORT_DIR}")
    print("\nClassification report:\n", report)
    print("\nRemember: test performance depends on dataset quality and may not generalise to new domains.")

if __name__ == "__main__":
    main()
