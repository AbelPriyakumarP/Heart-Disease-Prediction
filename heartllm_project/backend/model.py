import json, joblib
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR.parent / "models"

import os
import joblib
import json

import os
from pathlib import Path
import joblib
import json

def load_artifacts():
    base_dir = os.getenv(
        "MODEL_DIR",
        str(Path(__file__).resolve().parent.parent / "models")
    )
    files = ["preprocessor.pkl", "model.pkl", "meta.json"]
    for fname in files:
        fpath = os.path.join(base_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Required model file not found: {fpath}")
    pre = joblib.load(os.path.join(base_dir, "preprocessor.pkl"))
    model = joblib.load(os.path.join(base_dir, "model.pkl"))
    with open(os.path.join(base_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    return pre, model, meta

def _apply_aliases(incoming: Dict[str, Any], aliases: Dict[str, str]) -> Dict[str, Any]:
    if not aliases:
        return dict(incoming)
    out = dict(incoming)
    for k, v in list(incoming.items()):
        if k in aliases:
            canonical = aliases[k]
            # don't overwrite if canonical already provided explicitly
            out.setdefault(canonical, v)
    return out

def prepare_dataframe(features: Dict[str, Any], meta: dict) -> pd.DataFrame:
    aliases = meta.get("aliases", {})
    features = _apply_aliases(features, aliases)

    cols = meta.get("feature_columns", list(features.keys()))
    X = {c: [features.get(c, np.nan)] for c in cols}
    df = pd.DataFrame(X)

    # Coerce numeric columns and fill NaNs with training medians/modes
    num_cols = meta.get("numeric_columns", [])
    cat_cols = meta.get("categorical_columns", [])
    med = meta.get("numeric_medians", {}) or {}
    modes = meta.get("categorical_modes", {}) or {}

    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if c in med and df[c].isna().any():
                df[c] = df[c].fillna(med[c])

    for c in cat_cols:
        if c in df.columns and df[c].isna().any():
            df[c] = df[c].fillna(modes.get(c, df[c].mode(dropna=True).iloc[0] if not df[c].dropna().empty else None))

    return df[cols]

def predict_proba(pre, model, X_df) -> float:
    X = pre.transform(X_df)
    if hasattr(model, "predict_proba"):
        p = float(model.predict_proba(X)[0, 1])
    else:
        z = model.decision_function(X)[0]
        p = 1 / (1 + np.exp(-z))
    return p

def predict_label(probability: float, threshold: float = 0.5) -> int:
    return int(probability >= threshold)
