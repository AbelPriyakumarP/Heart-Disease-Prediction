import json, numpy as np
from typing import Dict, Any, Tuple
from sklearn.inspection import permutation_importance

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

def coefs_or_importances(model):
    if hasattr(model, "coef_"):
        return ("coefficients", model.coef_)
    if hasattr(model, "feature_importances_"):
        return ("feature_importances", model.feature_importances_)
    return ("none", None)

def explain_instance(pipeline, X_df_row) -> Tuple[str, dict]:
    model = pipeline[-1]
    method, values = coefs_or_importances(model)

    if HAS_SHAP:
        try:
            explainer = shap.Explainer(pipeline, feature_names=X_df_row.columns.tolist())
            sv = explainer(X_df_row)
            vals = sv.values[0].tolist() if hasattr(sv.values, "tolist") else None
            return ("shap", {"attributions": vals, "feature_names": X_df_row.columns.tolist()})
        except Exception:
            pass

    try:
        import pandas as pd
        X_dup = pd.concat([X_df_row]*16, ignore_index=True)
        y_dummy = [0,1]*8
        result = permutation_importance(pipeline, X_dup, y_dummy, n_repeats=3, random_state=0, scoring="roc_auc")
        imp = result.importances_mean.tolist()
        return ("permutation_importance", {"importances": imp, "feature_names": X_df_row.columns.tolist()})
    except Exception:
        if values is not None:
            vals = values[0].tolist() if hasattr(values, "__len__") and hasattr(values[0], "__len__") else (values.tolist() if hasattr(values, "tolist") else [])
            return (method, {"values": vals, "feature_names": X_df_row.columns.tolist()})
        return ("none", {"message": "No explanation method available"})
