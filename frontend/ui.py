import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Production LLM Microservice UI", layout="wide")
st.title("Enterprise Multi-Task LLM Service Hub")

# Health Status Bar
try:
    health = requests.get(f"{API_URL}/healthz", timeout=3).json()
    st.sidebar.success(f"API Online | Models: {len(health['models_loaded'])}")
except Exception:
    st.sidebar.error("API Offline (Ensure FastAPI is running)")

tab1, tab2, tab3 = st.tabs(["Sentiment Analysis", "Abstractive Summarization", "Causal Generation"])

with tab1:
    st.subheader("DistilBERT Sentiment Classifier")
    s_text = st.text_area("Input sentence:", "This production deployment architecture is highly optimized and scalable.")
    if st.button("Classify Sentiment"):
        with st.spinner("Evaluating..."):
            res = requests.post(f"{API_URL}/api/v1/sentiment", json={"text": s_text}).json()
            st.metric("Prediction", res["label"], f"Confidence: {res['confidence']*100:.2f}%")
            st.caption(f"Inference Latency: {res['latency_ms']:.2f} ms")

with tab2:
    st.subheader("T5 Abstractive Summarizer")
    sum_text = st.text_area("Long-form text:", "Artificial intelligence model serving architectures require strict decoupling of inference engines from API routing layers. Asynchronous workers combined with non-blocking event loops guarantee low tail latency.", height=150)
    col1, col2 = st.columns(2)
    max_len = col1.slider("Max Length", 20, 150, 50)
    min_len = col2.slider("Min Length", 5, 50, 15)
    if st.button("Summarize"):
        with st.spinner("Summarizing..."):
            res = requests.post(f"{API_URL}/api/v1/summarize", json={"text": sum_text, "max_length": max_len, "min_length": min_len}).json()
            st.success(res["summary"])
            st.caption(f"Inference Latency: {res['latency_ms']:.2f} ms")

with tab3:
    st.subheader("DistilGPT-2 Text Generation")
    prompt = st.text_input("Prompt:", "The key to resilient machine learning deployment is")
    c1, c2, c3 = st.columns(3)
    temp = c1.slider("Temperature", 0.1, 1.5, 0.7)
    top_p = c2.slider("Top-P", 0.1, 1.0, 0.9)
    tokens = c3.slider("Max Tokens", 10, 150, 40)
    if st.button("Generate"):
        with st.spinner("Generating..."):
            payload = {"prompt": prompt, "max_new_tokens": tokens, "temperature": temp, "top_p": top_p}
            res = requests.post(f"{API_URL}/api/v1/generate", json=payload).json()
            st.write(res["generated_text"])
            st.caption(f"Generated {res['tokens_generated']} tokens in {res['latency_ms']:.2f} ms")