from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.pipeline import make_pipeline
from .schemas import (
    PredictRequest, PredictResponse,
    ExplainRequest, ExplainResponse,
    WhatIfRequest, WhatIfResponse
)
from .model import load_artifacts, prepare_dataframe, predict_proba, predict_label
from .explain import explain_instance
from .recommend import get_suggestions
import traceback

app = FastAPI(title="HeartLLM API", version="1.0.3")

app.router.redirect_slashes = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

pre = model = meta = None
_load_error = None

def ensure_loaded():
    global pre, model, meta, _load_error
    if pre is None or model is None or meta is None:
        try:
            pre, model, meta = load_artifacts()
            _load_error = None
        except Exception as e:
            _load_error = f"{e}\n{traceback.format_exc()}"
            print("Model load error:", _load_error)
            pre = model = meta = None

@app.on_event("startup")
def on_startup():
    ensure_loaded()

@app.get("/")
def root():
    return {
        "name": "HeartLLM API",
        "version": app.version,
        "docs": "/docs",
        "schema": "/schema",
        "health": "/health",
        "routes": "/routes"
    }

@app.get("/routes")
def list_routes():
    return [{"path": r.path, "methods": list(r.methods)} for r in app.routes if hasattr(r, "methods")]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": pre is not None,
        "error": _load_error,
        "expected_features": meta.get("feature_columns") if meta else None
    }

@app.get("/schema")
def schema():
    ensure_loaded()
    if _load_error:
        raise HTTPException(status_code=500, detail=f"Model metadata not available. {_load_error}")
    if meta is None:
        raise HTTPException(status_code=500, detail="Model metadata not available.")
    return {
        "features": meta.get("feature_columns"),
        "numeric": meta.get("numeric_columns"),
        "categorical": meta.get("categorical_columns"),
        "aliases": meta.get("aliases", {}),
        "threshold": meta.get("threshold", 0.5),
        "metrics": meta.get("metrics", {}),
    }

@app.post("/predict", response_model=PredictResponse)
@app.post("/predict/", response_model=PredictResponse)
def predict(req: PredictRequest):
    ensure_loaded()
    if _load_error or pre is None or model is None or meta is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded. {_load_error}")
    try:
        X_df = prepare_dataframe(req.features, meta)
        p = predict_proba(pre, model, X_df)
        label = predict_label(p, threshold=meta.get("threshold", 0.5))
        return PredictResponse(
            probability=p,
            predicted_label=label,
            model_version=meta.get("model_version", "v1"),
            top_features=meta.get("top_features_global", []),
        )
    except Exception as e:
        print("Predict error:", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Bad input for prediction: {e}")

@app.post("/explain", response_model=ExplainResponse)
@app.post("/explain/", response_model=ExplainResponse)
def explain(req: ExplainRequest):
    ensure_loaded()
    if _load_error or pre is None or model is None or meta is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded. {_load_error}")
    try:
        X_df = prepare_dataframe(req.features, meta)
        pipeline = make_pipeline(pre, model)
        method, details = explain_instance(pipeline=pipeline, X_df_row=X_df)
        return ExplainResponse(method=method, details=details)
    except Exception as e:
        print("Explain error:", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Bad input for explain: {e}")

@app.post("/whatif", response_model=WhatIfResponse)
@app.post("/whatif/", response_model=WhatIfResponse)
def whatif(req: WhatIfRequest):
    ensure_loaded()
    if _load_error or pre is None or model is None or meta is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded. {_load_error}")
    try:
        X_df = prepare_dataframe(req.features, meta)
        p0 = predict_proba(pre, model, X_df)
        changed = dict(req.features); changed.update(req.changes)
        X_df2 = prepare_dataframe(changed, meta)
        p1 = predict_proba(pre, model, X_df2)
        return WhatIfResponse(original_probability=p0, new_probability=p1, delta=p1 - p0)
    except Exception as e:
        print("WhatIf error:", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Bad input for what-if: {e}")

@app.post("/suggest", response_model=PredictResponse)
@app.post("/suggest/", response_model=PredictResponse)
def suggest(req: PredictRequest):
    ensure_loaded()
    if _load_error or pre is None or model is None or meta is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded. {_load_error}")
    try:
        X_df = prepare_dataframe(req.features, meta)
        p = predict_proba(pre, model, X_df)
        label = predict_label(p, threshold=meta.get("threshold", 0.5))  # <-- Ensure label is int
        recs = get_suggestions(req.features, p)
        return PredictResponse(
            probability=p,
            predicted_label=label,  # <-- Always return an int
            model_version=meta.get("model_version", "v1"),
            top_features=recs,
        )
    except Exception as e:
        print("Suggest error:", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Bad input for suggest: {e}")