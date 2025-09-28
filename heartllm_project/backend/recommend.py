from typing import Dict, Any, List
from .utils.config import USE_LLM, LLM_PROVIDER, KB_DIR, GROQ_API_KEY
import os

# Set Groq API key from environment if using Groq as provider
if LLM_PROVIDER == "groq" and GROQ_API_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# Basic rule-based recommendations when LLM is disabled.
def rule_based_suggestions(features: Dict[str, Any], probability: float) -> List[str]:
    recs = []
    age = float(features.get("age", 0))
    chol = float(features.get("chol", features.get("cholesterol", 0)))
    trtbps = float(features.get("trtbps", features.get("resting_bp", features.get("trestbps", 0))))
    exng = int(features.get("exng", features.get("exercise_induced_angina", 0)))
    fbs = int(features.get("fbs", features.get("fasting_blood_sugar", 0)))
    oldpeak = float(features.get("oldpeak", 0))

    if probability >= 0.7:
        recs.append("Your risk is high. Consult a cardiologist for evaluation (ECG, stress test, lipid profile).")
    elif probability >= 0.4:
        recs.append("Moderate risk. Consider clinical evaluation and risk factor control in the next few weeks.")

    if chol and chol > 240:
        recs.append("Elevated cholesterol — aim for a heart-healthy diet (low saturated fat) and discuss statins with your doctor.")
    if trtbps and trtbps >= 140:
        recs.append("High resting BP — prioritize 30–45 min moderate exercise 5 days/week and salt reduction; talk to your doctor.")
    if exng == 1:
        recs.append("Exercise-induced angina reported — avoid strenuous activity until cleared by a clinician.")
    if fbs == 1:
        recs.append("High fasting blood sugar — screen for diabetes and start lifestyle modification.")
    if oldpeak and oldpeak > 2.0:
        recs.append("Significant ST depression — clinical follow-up recommended.")

    if not recs:
        recs.append("Maintain balanced diet, regular aerobic exercise, avoid smoking, and schedule periodic check-ups.")
    return recs

def llm_suggestions(features: Dict[str, Any], probability: float) -> List[str]:
    """Optional: use LangChain to draft suggestions referencing local KB."""
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain.docstore.document import Document
        from langchain.chains import RetrievalQA
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        # Build a tiny retriever from KB markdown
        kb_file = KB_DIR / "guidelines.md"
        text = kb_file.read_text(encoding="utf-8") if kb_file.exists() else ""
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
        docs = [Document(page_content=chunk) for chunk in splitter.split_text(text)]
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vs = FAISS.from_documents(docs, embedding=embeddings)
        retriever = vs.as_retriever(search_kwargs={"k": 3})

        # Use LLM_PROVIDER from config, do not use API keys directly here
        from langchain.chat_models import init_chat_model
        model_name = "gpt-4o-mini" if LLM_PROVIDER == "openai" else "llama3-8b-8192"
        model = init_chat_model(LLM_PROVIDER, model=model_name)

        query = f"""Suggest concise, non-prescriptive lifestyle and next-step guidance for this profile:
        features={features}, predicted_risk={probability:.2f}.
        Cite key points explicitly and keep the tone supportive. Avoid dosing or medical orders."""
        chain = RetrievalQA.from_chain_type(llm=model, retriever=retriever)
        ans = chain.run(query)
        return [ans]
    except Exception as e:
        # Fallback to rule-based if anything fails
        return rule_based_suggestions(features, probability)

def get_suggestions(features: Dict[str, Any], probability: float) -> List[str]:
    if USE_LLM:
        return llm_suggestions(features, probability)