"""Train and export the Random Forest diabetes prediction pipeline."""
import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as imbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes_prediction_dataset.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"


def recategorize_smoking(smoking_status: str) -> str:
    if smoking_status in ("never", "No Info"):
        return "non-smoker"
    if smoking_status == "current":
        return "current"
    return "past_smoker"


def export_browser_model(pipeline: imbPipeline, output_path: Path) -> None:
    """Export fitted preprocessor and Random Forest trees to compact JSON for static hosting."""
    preprocessor = pipeline.named_steps["preprocessor"]
    scaler = preprocessor.named_transformers_["num"]
    encoder = preprocessor.named_transformers_["cat"]
    rf = pipeline.named_steps["classifier"]

    trees = []
    for est in rf.estimators_:
        tree = est.tree_
        probs = []
        for val in tree.value:
            counts = val[0]
            total = float(counts[0] + counts[1])
            probs.append(round(float(counts[1] / total) if total > 0 else 0.0, 6))
        trees.append(
            {
                "f": [int(x) for x in tree.feature],
                "t": [round(float(x), 6) for x in tree.threshold],
                "l": [int(x) for x in tree.children_left],
                "r": [int(x) for x in tree.children_right],
                "p": probs,
            }
        )

    payload = {
        "num_features": ["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"],
        "scaler_mean": [round(float(x), 6) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 6) for x in scaler.scale_],
        "cat_categories": [[str(c) for c in cats] for cats in encoder.categories_],
        "trees": trees,
    }
    output_path.write_text(json.dumps(payload, separators=(",", ":")))


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    df = df[df["gender"] != "Other"].copy()
    df["smoking_history"] = df["smoking_history"].apply(recategorize_smoking)

    X = df.drop("diabetes", axis=1)
    y = df["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                ["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"],
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["gender", "smoking_history"]),
        ]
    )

    pipeline = imbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("over", SMOTE(sampling_strategy=0.1, random_state=42)),
            ("under", RandomUnderSampler(sampling_strategy=0.5, random_state=42)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=50,
                    max_depth=10,
                    min_samples_leaf=2,
                    min_samples_split=10,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    feature_names = [
        "Age",
        "BMI",
        "HbA1c Level",
        "Blood Glucose",
        "Hypertension",
        "Heart Disease",
    ] + list(
        pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(["gender", "smoking_history"])
    )
    importances = pipeline.named_steps["classifier"].feature_importances_
    top_features = sorted(
        [
            {"feature": str(name), "importance": round(float(val), 4)}
            for name, val in zip(feature_names, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )[:6]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACTS_DIR / "model_pipeline.joblib")

    metrics = {
        "dataset_rows_cleaned": int(len(df)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "positive_precision": round(float(report["1"]["precision"]), 4),
        "positive_recall": round(float(report["1"]["recall"]), 4),
        "positive_f1": round(float(report["1"]["f1-score"]), 4),
        "top_features": top_features,
    }
    metrics_json = json.dumps(metrics, indent=2)
    (ARTIFACTS_DIR / "model_metrics.json").write_text(metrics_json)
    (STATIC_DIR / "model_metrics.json").write_text(metrics_json)
    export_browser_model(pipeline, STATIC_DIR / "model.json")
    print("Saved artifacts + static/model.json:", metrics["accuracy"])


if __name__ == "__main__":
    main()
