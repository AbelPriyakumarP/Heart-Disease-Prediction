import argparse, json, joblib, warnings
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, classification_report
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

DEFAULT_TARGET_CANDIDATES = [
    "output", "target", "HeartDisease", "heart_disease", "label", "Outcome",
    "Heart Attack Risk"
]

def infer_target(df: pd.DataFrame, explicit_target: str | None) -> str:
    if explicit_target and explicit_target in df.columns:
        return explicit_target
    for c in DEFAULT_TARGET_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"Target not found. Candidates tried: {DEFAULT_TARGET_CANDIDATES}. Columns={list(df.columns)}")

def detect_types(df: pd.DataFrame, target: str):
    numeric, categorical = [], []
    for c in df.columns:
        if c == target:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            if df[c].nunique() <= 10 and not c.lower().endswith("age") and "oldpeak" not in c.lower():
                categorical.append(c)
            else:
                numeric.append(c)
        else:
            categorical.append(c)
    return numeric, categorical

def build_pipeline(numeric_cols, categorical_cols, model_type: str = "logreg"):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ])
    if model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42, class_weight="balanced_subsample"
        )
    else:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe

def to_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    else:
        return obj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", type=str, default="data/heart_attack_prediction_dataset.csv")
    ap.add_argument("--target", type=str, default=None)
    ap.add_argument("--model", type=str, choices=["logreg","rf"], default="logreg")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(args.data_path)
    target = infer_target(df, args.target)
    y = df[target].astype(int).values
    X = df.drop(columns=[target])

    numeric_cols, categorical_cols = detect_types(X, target)
    pipe = build_pipeline(numeric_cols, categorical_cols, model_type=args.model)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe.fit(X_train, y_train)

    # Evaluate
    try:
        y_prob = pipe.predict_proba(X_test)[:, 1]
    except Exception:
        z = pipe.decision_function(X_test)
        y_prob = 1/(1+np.exp(-z))

    auc = roc_auc_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    report = classification_report(y_test, (y_prob >= args.threshold).astype(int), output_dict=True)

    numeric_medians = {k: to_serializable(v) for k, v in (X[numeric_cols].median(numeric_only=True).to_dict() if numeric_cols else {}).items()}
    cat_modes = {}
    for c in categorical_cols:
        try:
            cat_modes[c] = to_serializable(X[c].mode(dropna=True).iloc[0])
        except Exception:
            cat_modes[c] = None

    meta = {
        "model_version": "v1",
        "threshold": float(args.threshold),
        "feature_columns": [str(x) for x in X.columns.tolist()],
        "numeric_columns": [str(x) for x in numeric_cols],
        "categorical_columns": [str(x) for x in categorical_cols],
        "metrics": {"auc": float(auc), "brier": float(brier)},
        "report": json.loads(json.dumps(report, default=to_serializable)),
        "top_features_global": [str(x) for x in (numeric_cols[:5] + categorical_cols[:5])],
        "numeric_medians": numeric_medians,
        "categorical_modes": cat_modes,
        "aliases": {
            "trestbps": "trtbps", "resting_bp": "trtbps",
            "cholesterol": "chol", "thalach": "thalachh",
            "thalach_max": "thalachh", "ca": "caa",
            "thal": "thall", "slope": "slp",
            "sex_male": "sex", "restecg_results": "restecg"
        }
    }

    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    joblib.dump(pre, models_dir / "preprocessor.pkl")
    joblib.dump(clf, models_dir / "model.pkl")
    # Write meta.json atomically to avoid partial writes
    tmp_meta_path = models_dir / "meta.json.tmp"
    with open(tmp_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=to_serializable)
    (models_dir / "meta.json").write_text(tmp_meta_path.read_text(encoding="utf-8"), encoding="utf-8")
    tmp_meta_path.unlink()

    print(f"Saved artifacts to {models_dir}")
    print("AUC:", auc, "Brier:", brier)

if __name__ == "__main__":
    main()