# HeartLLM — Heart Disease Prediction (ML + FastAPI + Streamlit + (optional) LangChain)

A clean, production-ready template:

- **ML core**: Scikit-learn pipeline (LogReg baseline + RandomForest option), calibration, metrics.
- **API**: FastAPI with `/predict`, `/explain`, `/whatif`.
- **UI**: Streamlit form + charts + backend integration.
- **Suggestions**: Rule-based + (optional) LLM via LangChain if keys configured.
- **Explainability**: Model coefficients/feature importance; SHAP (optional if installed).

## Folder Layout
```
heartllm_project/
├─ backend/
│  ├─ app.py                 # FastAPI app
│  ├─ model.py               # Load/train/predict helpers
│  ├─ schemas.py             # Pydantic schemas
│  ├─ explain.py             # Explainability (coef/importances/SHAP if available)
│  ├─ recommend.py           # Suggestions (rule-based + optional LLM via LangChain)
│  └─ utils/config.py        # Config helpers
├─ frontend/
│  └─ streamlit_app.py       # Streamlit UI
├─ data/
│  └─ heart_attack_prediction_dataset.csv  # (place your CSV here)
├─ kb/
│  └─ guidelines.md          # Short knowledge base for RAG suggestions
├─ models/
│  ├─ preprocessor.pkl
│  ├─ model.pkl
│  └─ metadata.json
├─ tests/
│  └─ test_api.py
├─ train.py                  # Training script (saves artifacts to models/)
├─ requirements.txt
└─ README.md
```

## Quickstart

1) **Create & activate venv**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2) **Install deps**
```bash
pip install -r requirements.txt
```

3) **Add data**
- Put your CSV in `data/heart_attack_prediction_dataset.csv`
  - If your file is elsewhere, set `--data_path` in `train.py`.

4) **Train model & save artifacts**
```bash
python train.py --data_path data/heart_attack_prediction_dataset.csv --target output
```

5) **Run backend**
```bash
uvicorn backend.app:app --reload --port 8000
```

6) **Run frontend**
```bash
streamlit run frontend/streamlit_app.py
```

### Optional: Enable LLM Suggestions (LangChain)
Set environment variables and install extra packages if you want LLM-backed suggestions:
```bash
# Choose one provider and set key(s):
export OPENAI_API_KEY=sk-...
# or GROQ_API_KEY=...
# Windows (PowerShell): $env:OPENAI_API_KEY="sk-..."

# Enable LLM in app
export USE_LLM=1
export LLM_PROVIDER=openai   # or groq
```

Then restart the backend. If USE_LLM is not set, you still get rule-based suggestions.

### Notes
- **SHAP** is optional. If installed, `/explain` includes SHAP attributions.
- The API returns interpreted feature names. For unknown schema, training script infers types.
- Change model type (logreg vs randomforest) via `--model` in `train.py`.

---

© 2025 HeartLLM Template
