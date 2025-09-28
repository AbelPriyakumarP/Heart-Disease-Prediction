import os
import json
import time
import requests
import pandas as pd
import streamlit as st

# -----------------------------
# App Config
# -----------------------------
st.set_page_config(
    page_title="HeartLLM — Advanced UI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Sidebar: Settings
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    default_api = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
    API_URL = st.text_input("Backend URL", value=default_api, help="e.g., http://localhost:8000").rstrip("/")
    HEALTH_TIMEOUT = st.slider("Health timeout (s)", min_value=3, max_value=30, value=10)
    POST_TIMEOUT = st.slider("Request timeout (s)", min_value=5, max_value=60, value=20)
    st.caption("Tip: If running in WSL/VM/remote, use the host IP and exposed port.")
    st.divider()
    st.subheader("🎨 UI")
    compact = st.toggle("Compact layout", value=False)
    st.caption("Compact reduces spacing in forms and tables.")

# Compact CSS
if compact:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 0.8rem; padding-bottom: 1rem;}
        div[data-testid="stMetricValue"] {font-size: 1.5rem;}
        .stTabs [data-baseweb="tab-list"] {gap: 6px;}
        </style>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------
# Helpers
# -----------------------------
def call_api(method: str, path: str, json_payload=None, timeout=15):
    url = f"{API_URL}{path}"
    try:
        resp = requests.request(method=method.upper(), url=url, json=json_payload, timeout=timeout)
        if resp.status_code != 200:
            return None, f"{resp.status_code} {resp.reason}: {resp.text}"
        return resp.json(), None
    except Exception as e:
        return None, str(e)

def load_health():
    return call_api("GET", "/health", timeout=HEALTH_TIMEOUT)

def load_schema():
    return call_api("GET", "/schema", timeout=HEALTH_TIMEOUT)

def df_to_csv_download(df: pd.DataFrame, name: str = "results.csv"):
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download results CSV", data=csv_bytes, file_name=name, mime="text/csv")

def render_bar(values, labels, title="Attributions"):
    if values is None or labels is None or len(values) != len(labels):
        st.info("No chartable explanation found.")
        return
    s = pd.Series(values, index=labels).sort_values(ascending=False)
    st.write(f"**{title}**")
    st.bar_chart(s)

# -----------------------------
# Session State
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "schema" not in st.session_state:
    st.session_state.schema = None

# -----------------------------
# Header + Health
# -----------------------------
left, right = st.columns([0.7, 0.3])
with left:
    st.title("❤️ HeartLLM — Heart Disease Risk, Explanations & Suggestions")
    st.caption("ML core + FastAPI backend + optional LLM guidance (LangChain)")

with right:
    health, err = load_health()
    if err:
        st.error(f"Backend not reachable at {API_URL}\n\n{err}")
    else:
        st.success("Backend reachable")
        st.json(health)

# -----------------------------
# Schema (Features) Loader
# -----------------------------
schema, err = load_schema()
if err:
    st.warning("Schema unavailable — UI will use generic defaults. Train the model and check /schema.")
else:
    st.session_state.schema = schema

# Determine feature list and types
if st.session_state.schema:
    FEATURES = schema.get("features", []) or []
    NUMERIC = set(schema.get("numeric", []) or [])
    CATEG = set(schema.get("categorical", []) or [])
    ALIASES = schema.get("aliases", {}) or {}
    THRESHOLD = float(schema.get("threshold", 0.5))
else:
    # Fallback defaults (Cleveland-style)
    FEATURES = ["age","sex","cp","trtbps","chol","fbs","restecg","thalachh","exng","oldpeak","slp","caa","thall"]
    NUMERIC = set(["age","trtbps","chol","thalachh","oldpeak"])
    CATEG = set([c for c in FEATURES if c not in NUMERIC])
    ALIASES = {}
    THRESHOLD = 0.5

# -----------------------------
# Tabs
# -----------------------------
tab_predict, tab_explain, tab_whatif, tab_batch, tab_history = st.tabs(
    ["🔮 Predict", "🔎 Explain", "🔁 What-If", "📦 Batch Scoring", "🕘 History"]
)

# -----------------------------
# Predict Tab
# -----------------------------
with tab_predict:
    st.subheader("Patient Features")
    st.caption("Provide patient inputs and hit **Predict**. Aliases accepted (e.g., trestbps → trtbps) if backend metadata includes them.")

    # Build dynamic form
    defaults = {
        "age": 56, "sex": 1, "cp": 2, "trtbps": 140, "chol": 250,
        "fbs": 0, "restecg": 1, "thalachh": 130, "exng": 0,
        "oldpeak": 1.2, "slp": 1, "caa": 0, "thall": 2
    }
    with st.form("predict_form", clear_on_submit=False):
        cols = st.columns(4)
        values = {}
        for i, f in enumerate(FEATURES):
            col = cols[i % 4]
            with col:
                if f in NUMERIC:
                    val = defaults.get(f, 0.0)
                    values[f] = st.number_input(f, value=float(val))
                else:
                    val = defaults.get(f, 0)
                    values[f] = st.number_input(f, value=int(val), step=1)
        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        with st.spinner("Predicting..."):
            data, err = call_api("POST", "/predict", json_payload={"features": values}, timeout=POST_TIMEOUT)
        if err:
            st.error(f"Backend error: {err}")
        elif "probability" not in data:
            st.error(f"Unexpected response (no 'probability'): {data}")
        else:
            st.success("Prediction complete")
            prob = float(data["probability"])
            label = int(data["predicted_label"])
            top_feats = data.get("top_features", [])

            c1, c2, c3 = st.columns([0.25, 0.25, 0.5])
            with c1:
                st.metric("Risk Probability", f"{prob:.2%}")
            with c2:
                st.metric("Prediction", "High Risk" if label == 1 else "Low Risk")
            with c3:
                if top_feats:
                    st.write("Top global features:", ", ".join(top_feats))

            # Suggestions
            with st.expander("📝 Suggestions (rule-based or LLM)", expanded=True):
                sdata, serr = call_api("POST", "/suggest", json_payload={"features": values}, timeout=POST_TIMEOUT)
                if serr:
                    st.error(f"Suggest error: {serr}")
                else:
                    st.metric("Risk (again)", f"{sdata.get('probability', prob):.2%}")
                    # Show suggestions from either key
                    suggestions = sdata.get("suggestions") or sdata.get("top_features") or []
                    for s in suggestions:
                        st.write("•", s)
                    st.caption("Note: Educational information only — not medical advice.")

            # Save to history
            st.session_state.history.append(
                {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "features": values, "probability": prob, "label": label}
            )

# -----------------------------
# Explain Tab
# -----------------------------
with tab_explain:
    st.subheader("Explain a Prediction")
    st.caption("Uses the same inputs as Predict. Returns method (SHAP/Permutation/Coefs) and per-feature values if available.")
    # Reuse last values or start from defaults
    starting = st.session_state.history[-1]["features"] if st.session_state.history else {
        "age": 56, "sex": 1, "cp": 2, "trtbps": 140, "chol": 250,
        "fbs": 0, "restecg": 1, "thalachh": 130, "exng": 0,
        "oldpeak": 1.2, "slp": 1, "caa": 0, "thall": 2
    }

    with st.form("explain_form"):
        cols = st.columns(4)
        values = {}
        for i, f in enumerate(FEATURES):
            col = cols[i % 4]
            with col:
                if f in NUMERIC:
                    values[f] = st.number_input(f, value=float(starting.get(f, 0.0)))
                else:
                    values[f] = st.number_input(f, value=int(starting.get(f, 0)))
        do_explain = st.form_submit_button("Explain", use_container_width=True)

    if do_explain:
        with st.spinner("Explaining..."):
            data, err = call_api("POST", "/explain", json_payload={"features": values}, timeout=POST_TIMEOUT)
        if err:
            st.error(f"Explain error: {err}")
        else:
            st.write("**Method:**", data.get("method", "unknown"))
            details = data.get("details", {})
            st.json(details)
            # Try to render a bar if available (SHAP values or importances)
            if "attributions" in details and "feature_names" in details:
                render_bar(details["attributions"], details["feature_names"], title="Feature Attributions")
            elif "importances" in details and "feature_names" in details:
                render_bar(details["importances"], details["feature_names"], title="Permutation Importances")

# -----------------------------
# What-If Tab
# -----------------------------
with tab_whatif:
    st.subheader("What-If Analysis")
    st.caption("Change one or more fields and compare the risk delta.")

    base = st.session_state.history[-1]["features"] if st.session_state.history else {
        "age": 56, "sex": 1, "cp": 2, "trtbps": 140, "chol": 250,
        "fbs": 0, "restecg": 1, "thalachh": 130, "exng": 0,
        "oldpeak": 1.2, "slp": 1, "caa": 0, "thall": 2
    }

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Base Features**")
        st.json(base)
    with c2:
        st.write("**Change Set** (only enter fields you want to change)")
        changes = {}
        w_cols = ["trtbps", "chol", "thalachh", "oldpeak", "cp", "exng", "fbs"]
        for w in w_cols:
            if w in NUMERIC:
                newv = st.number_input(f"{w} (new)", value=float(base.get(w, 0.0)))
                if newv != float(base.get(w, 0.0)):
                    changes[w] = newv
            else:
                newv = st.number_input(f"{w} (new)", value=int(base.get(w, 0)))
                if newv != int(base.get(w, 0)):
                    changes[w] = newv

    if st.button("Run What-If", use_container_width=True):
        payload = {"features": base, "changes": changes}
        with st.spinner("Computing delta..."):
            data, err = call_api("POST", "/whatif", json_payload=payload, timeout=POST_TIMEOUT)
        if err:
            st.error(f"What-If error: {err}")
        else:
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Original Risk", f"{data['original_probability']:.2%}")
            with c2: st.metric("New Risk", f"{data['new_probability']:.2%}")
            with c3: st.metric("Δ Change", f"{data['delta']:+.2%}")

# -----------------------------
# Batch Scoring Tab
# -----------------------------
with tab_batch:
    st.subheader("Batch Scoring (CSV)")
    st.caption("Upload a CSV with the same feature columns as the model. The API will score each row and return probabilities and labels.")

    eg_cols = ", ".join(FEATURES)
    st.code(f"Required columns (order can vary): {eg_cols}", language="text")

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file:
        df = pd.read_csv(file)
        st.write("Preview:", df.head())
        if st.button("Score CSV", use_container_width=True):
            results = []
            errors = []
            with st.spinner("Scoring rows..."):
                for idx, row in df.iterrows():
                    feat = row.to_dict()
                    data, err = call_api("POST", "/predict", json_payload={"features": feat}, timeout=POST_TIMEOUT)
                    if err or not data or "probability" not in data:
                        errors.append({"row": int(idx), "error": err or f"Bad response: {data}"})
                        results.append({"probability": None, "predicted_label": None})
                    else:
                        results.append({"probability": data["probability"], "predicted_label": data["predicted_label"]})
            out = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
            st.success("Scoring completed")
            st.dataframe(out if not compact else out.head(25), use_container_width=True)
            df_to_csv_download(out, name="batch_scores.csv")
            if errors:
                with st.expander("Errors", expanded=False):
                    st.write(pd.DataFrame(errors))

# -----------------------------
# History Tab
# -----------------------------
with tab_history:
    st.subheader("Recent Predictions")
    if not st.session_state.history:
        st.info("No predictions yet.")
    else:
        hist_df = pd.DataFrame([
            {"time": h["ts"], "probability": h["probability"], "label": h["label"], **h["features"]}
            for h in st.session_state.history[::-1]
        ])
        st.dataframe(hist_df, use_container_width=True)
        df_to_csv_download(hist_df, name="history.csv")

st.caption("⚠️ This app provides educational information only and is **not** medical advice.")