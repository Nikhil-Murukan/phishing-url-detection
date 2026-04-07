import streamlit as st
import pandas as pd
from src.utils.inference import predict_url
import time

# Page configuration
st.set_page_config(
    page_title="Phish Killer | Malicious Link Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .result-card {
        padding: 2.5rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .malicious {
        background-color: rgba(255, 75, 75, 0.1);
        border: 2px solid #ff4b4b;
    }
    .legitimate {
        background-color: rgba(40, 167, 69, 0.1);
        border: 2px solid #28a745;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🛡️ Phish Killer")
    st.markdown("---")
    st.markdown("""
    ### About
    Detect malicious URLs using **Tightly-Bound Domain Features (TBDF)** and **DGA Scoring**.
    
    ### Model
    - **XGBoost Classifier**
    - Accuracy: ~94.1%
    - 16 engineered features
    """)

# Main UI
st.title("🛡️ Phish Killer Dashboard")
st.write("Enter a URL below to check its risk profile using our AI detection engine.")

url_input = st.text_input("URL to Analyze", placeholder="e.g., https://secure-account-verify.net", label_visibility="collapsed")
analyze_btn = st.button("Analyze Link")

if analyze_btn or url_input:
    if not url_input.startswith(("http://", "https://")):
        st.warning("Please include the protocol (http:// or https://) for accurate analysis.")
    
    with st.spinner("Analyzing risk factors..."):
        time.sleep(1) # For UX effect
        result = predict_url(url_input)
    
    # Header Result
    if result["prediction"] == "Malicious":
        st.markdown(f'<div class="result-card malicious"><h2>🚨 Verdict: MALICIOUS</h2><p>Risk Score: {result["probability"]:.2%}</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-card legitimate"><h2>✅ Verdict: LEGITIMATE</h2><p>Risk Score: {result["probability"]:.2%}</p></div>', unsafe_allow_html=True)

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    feat = result["features"]
    
    with col1:
        st.metric("DGA Score", f"{feat['dga_score']:.2f}")
    with col2:
        st.metric("Domain Entropy", f"{feat['entropy']:.2f}")
    with col3:
        st.metric("Domain Length", feat['domain_length'])
    with col4:
        st.metric("Subdomains", feat['num_subdomains'])

    # Feature Insights
    st.markdown("### 🔍 Risk Factor Breakdown")
    
    feat_df = pd.DataFrame(list(feat.items()), columns=["Feature", "Value"])
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.write("#### Lexical Features")
        st.dataframe(feat_df.iloc[:8], use_container_width=True)
    with c2:
        st.write("#### Structural Features")
        st.dataframe(feat_df.iloc[8:], use_container_width=True)

    st.markdown("---")
    st.caption("Disclaimer: This tool is for educational purposes. Always verify links manually before entering credentials.")
