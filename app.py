from dotenv import load_dotenv
import os
import google.generativeai as genai

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

import streamlit as st
import json
import faiss
import numpy as np
import re

from sentence_transformers import SentenceTransformer
from google.api_core.exceptions import ResourceExhausted
from eligibility import extract_profile, get_eligible_schemes, evaluate_income_eligibility, extract_income_requirement, INCOME_MATCH, INCOME_NO_MATCH, INCOME_UNKNOWN, INCOME_NOT_SPECIFIED
from metadata_filter import extract_tags, filter_schemes_by_tags
from hybrid_retriever import hybrid_search
from citizen_profile import CitizenProfile, STATE_OPTIONS, profile_form_schema
from fpdf import FPDF


UI_ONLY_MODE = False

# Category Exclusion (caste conflict filtering)
CATEGORY_EXCLUDE = {
    "sc": {"Scheduled Tribe", "OBC", "Vimukta Jatis And Nomadic Tribes", "Vimukta Jatis & Nomadic Tribes"},
    "st": {"Scheduled Caste", "OBC", "Vimukta Jatis And Nomadic Tribes", "Vimukta Jatis & Nomadic Tribes"},
    "obc": {"Scheduled Caste", "Scheduled Tribe", "Vimukta Jatis And Nomadic Tribes", "Vimukta Jatis & Nomadic Tribes"},
}

def _has_conflict(scheme_tags, exclude_tags):
    if not exclude_tags:
        return False
    for tag in (scheme_tags or []):
        if tag in exclude_tags:
            return True
    return False


# Occupation-to-tag mapping for intent-based filtering
# When profile has an occupation, schemes must match at least one tag here
OCCUPATION_INTENT_TAGS = {
    "Student": {"student", "scholarship", "education", "academic", "college", "university", "school", "fellowship", "internship"},
    "Farmer": {"farmer", "agriculture", "agricultural", "farming", "krishi", "kisan", "cultivator", "animal husbandry", "livestock", "poultry", "dairy", "fisheries", "fishing"},
    "Entrepreneur / business owner": {"entrepreneur", "business", "startup", "enterprise", "self employed", "msme"},
    "Salaried worker": {"worker", "salaried", "employee", "labour", "labor", "organized worker", "industrial worker"},
    "Daily wage / construction worker": {"worker", "construction", "labour", "labor", "daily wage", "unorganized worker"},
}


# --------------------------------
# Page Setup
# --------------------------------
st.set_page_config(
    page_title="SchemeSaarti - Government Scheme Assistant",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.main { background-color: #f5f7fa; }

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1f3a 0%, #0f172a 100%) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] label {
    color: #cbd5e1 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] {
    color: #e2e8f0 !important;
}

/* Move sidebar to right */
section[data-testid="stSidebar"] {
    direction: rtl;
}
section[data-testid="stSidebar"] > div {
    direction: ltr;
}

.gov-header {
    background: linear-gradient(90deg,#FF9933,#FFFFFF,#138808);
    padding:20px;
    border-radius:15px;
    box-shadow:0px 3px 12px rgba(0,0,0,0.1);
    text-align:center;
    margin-bottom:20px;
}
.gov-header h1 {
    font-size: 3rem;
    font-weight: 900;
    color: #0F172A;
    text-shadow: 2px 2px 6px rgba(0,0,0,0.25);
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.gov-subtitle{ font-size:18px; color:#374151; }
.gov-banner{
    background:#002147;
    color:white;
    padding:10px;
    border-radius:10px;
    text-align:center;
    margin-top:10px;
    margin-bottom:20px;
}

/* Chat Bubbles */
.user-bubble {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
}
.assistant-bubble {
    background: white;
    color: #1f2937;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 0;
    max-width: 80%;
    border: 1px solid #e5e7eb;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

/* Scheme Cards */
.scheme-card {
    background: #1a1f2e;
    border-radius: 12px;
    padding: 16px;
    margin: 12px 0;
    border-left: 4px solid #10b981;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    transition: transform 0.2s, box-shadow 0.2s;
}
.scheme-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
}
.scheme-card-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 8px;
}
.scheme-card-desc {
    color: #94a3b8;
    font-size: 0.9rem;
    line-height: 1.5;
}

/* Score Badges */
.score-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 2px;
}
.score-high { background: #d1fae5; color: #065f46; }
.score-medium { background: #fef3c7; color: #92400e; }
.score-low { background: #fee2e2; color: #991b1b; }

/* Income Status Badges */
.income-match {
    background: #d1fae5;
    color: #065f46;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.85rem;
}
.income-no-match {
    background: #fee2e2;
    color: #991b1b;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.85rem;
}
.income-unknown {
    background: #fef3c7;
    color: #92400e;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.85rem;
}
.income-not-specified {
    background: #f3f4f6;
    color: #6b7280;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.85rem;
}

/* Profile Card */
.profile-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 16px;
    border-radius: 12px;
    margin: 12px 0;
}
.profile-card-title {
    font-size: 1rem;
    font-weight: 600;
    margin-bottom: 12px;
}
.profile-card-item {
    display: flex;
    align-items: center;
    margin: 6px 0;
    font-size: 0.9rem;
}
.profile-card-icon {
    margin-right: 8px;
}

/* Loading Spinner */
.loading-spinner {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
}
.spinner {
    border: 3px solid #f3f4f6;
    border-top: 3px solid #667eea;
    border-radius: 50%;
    width: 30px;
    height: 30px;
    animation: spin 1s linear infinite;
    margin-right: 10px;
}
@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

/* Why Retrieved Section */
.why-scheme-card {
    background: #1a1f2e;
    border-radius: 12px;
    padding: 16px;
    margin: 12px 0;
    border-left: 4px solid #8b5cf6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.2);
}
.why-scheme-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 10px;
}
.why-score-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin: 8px 0;
}
.why-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-sim {
    background: rgba(59,130,246,0.15);
    color: #60a5fa;
    border: 1px solid rgba(59,130,246,0.3);
}
.badge-bm25 {
    background: rgba(16,185,129,0.15);
    color: #34d399;
    border: 1px solid rgba(16,185,129,0.3);
}
.badge-final {
    background: rgba(139,92,246,0.15);
    color: #a78bfa;
    border: 1px solid rgba(139,92,246,0.3);
}
.badge-method {
    background: rgba(251,191,36,0.15);
    color: #fbbf24;
    border: 1px solid rgba(251,191,36,0.3);
}
.badge-rank {
    background: rgba(244,63,94,0.15);
    color: #fb7185;
    border: 1px solid rgba(244,63,94,0.3);
}
.why-reasons {
    margin-top: 8px;
}
.why-reason-item {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 8px;
    margin: 2px 4px 2px 0;
    border-radius: 6px;
    font-size: 0.8rem;
    background: rgba(34,197,94,0.1);
    color: #86efac;
    border: 1px solid rgba(34,197,94,0.2);
}
.why-reason-item.neg {
    background: rgba(239,68,68,0.1);
    color: #fca5a5;
    border: 1px solid rgba(239,68,68,0.2);
}
.why-income-ok {
    color: #34d399;
    font-weight: 600;
}
.why-income-bad {
    color: #f87171;
    font-weight: 600;
}
.why-income-unk {
    color: #fbbf24;
    font-weight: 600;
}
.why-tags {
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
}
.why-tag {
    background: rgba(99,102,241,0.12);
    color: #a5b4fc;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75rem;
    border: 1px solid rgba(99,102,241,0.2);
}

/* Comparison Table */
.compare-table {
    width: 100%;
    border-collapse: collapse;
    margin: 16px 0;
    background: #111827;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3);
}
.compare-table th {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 12px 16px;
    text-align: left;
    font-weight: 600;
}
.compare-table td {
    padding: 12px 16px;
    border-bottom: 1px solid #1e293b;
    color: #e2e8f0;
    background: #1a2332;
}
.compare-table tr:nth-child(even) td {
    background: #1e293b;
}
.compare-table tr:hover td {
    background: #263248;
}
.compare-badge {
    display: inline-block;
    padding: 4px 8px;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 500;
}
.compare-eligible {
    background: #d1fae5;
    color: #065f46;
}
.compare-not-eligible {
    background: #fee2e2;
    color: #991b1b;
}
.compare-unknown {
    background: #fef3c7;
    color: #92400e;
}

/* LLM Response Styling */
.llm-response {
    background: linear-gradient(135deg, #1a1f3a, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    margin: 8px 0;
    color: #e2e8f0;
    line-height: 1.7;
}
.llm-response h1, .llm-response h2, .llm-response h3, .llm-response h4 {
    color: #60a5fa;
    margin-top: 16px;
    margin-bottom: 8px;
}
.llm-response ul, .llm-response ol {
    padding-left: 20px;
    margin: 8px 0;
}
.llm-response li {
    margin-bottom: 6px;
    color: #cbd5e1;
}
.llm-response strong {
    color: #f1f5f9;}
.llm-response em {
    color: #94a3b8;
}
.llm-response p {
    margin-bottom: 12px;
}
.llm-response b {
    color: #93c5fd;
}
.llm-response .llm-header {
    background: linear-gradient(135deg, #1e3a5f, #2563eb);
    color: white;
    padding: 12px 16px;
    border-radius: 8px;
    margin-bottom: 16px;
    font-weight: 600;
    font-size: 1.05rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.llm-response .llm-scheme-name {
    background: rgba(96, 165, 250, 0.1);
    border-left: 3px solid #60a5fa;
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin: 16px 0 8px 0;
    font-weight: 700;
    font-size: 1.05rem;
    color: #f1f5f9;
}
.llm-response .llm-section {
    background: rgba(30, 41, 59, 0.5);
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
}
.llm-response .llm-label {
    color: #60a5fa;
    font-weight: 600;
    font-size: 0.9rem;
}
.compare-checkbox {
    margin-right: 8px;
}

/* Stats Row */
.stats-row {
    display: flex;
    justify-content: center;
    gap: 30px;
    padding: 12px 20px;
    margin: -10px 0 20px 0;
    background: rgba(0,33,71,0.85);
    border-radius: 10px;
    flex-wrap: wrap;
}
.stat-item {
    display: flex;
    align-items: center;
    gap: 8px;
    color: white;
    font-size: 0.95rem;
}
.stat-number {
    font-weight: 700;
    font-size: 1.1rem;
    color: #FFD700;
}

/* Welcome Screen */
.welcome-card {
    background: linear-gradient(135deg, #1a1f3a 0%, #0f172a 100%);
    border-radius: 16px;
    padding: 40px 30px;
    text-align: center;
    border: 1px solid #334155;
    margin: 20px 0;
}
.welcome-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 8px;
}
.welcome-subtitle {
    font-size: 1rem;
    color: #94a3b8;
    margin-bottom: 24px;
}
.suggestion-chips {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    margin-top: 16px;
}
.suggestion-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 10px 18px;
    background: white;
    border: 1px solid #cbd5e1;
    border-radius: 24px;
    color: #334155;
    font-size: 0.9rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.suggestion-chip:hover {
    border-color: #667eea;
    background: #f0f4ff;
    color: #667eea;
    transform: translateY(-1px);
    box-shadow: 0 3px 8px rgba(102,126,234,0.2);
}

/* Suggestion chip button overrides for dark theme */
[data-testid="stButton"] button {
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 24px !important;
    padding: 10px 18px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 2px 6px rgba(37,99,235,0.3) !important;
}
[data-testid="stButton"] button:hover {
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(37,99,235,0.4) !important;
}

/* Feature row icons */
.feat-icon {
    margin-right: 6px;
}

/* Comparison table alternating colors */
.compare-table tr:nth-child(odd) td {
    background: #1a2332;
}
.compare-table tr:nth-child(even) td {
    background: #1e293b;
}
.compare-table td.feature-label {
    font-weight: 600;
    background: #0f172a !important;
    color: #60a5fa;
}

</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------
# Load Schemes (must be before stats row)
# --------------------------------
@st.cache_data
def load_schemes():
    with open("data/enriched_schemes.json", "r", encoding="utf-8") as f:
        return json.load(f)

schemes = load_schemes()

st.markdown(
    """
<div class="gov-header">
    <h1>🏛️ SchemeSaarti</h1>
    <div class="gov-subtitle">
        AI Powered Government Scheme Discovery & Eligibility Portal
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class='gov-banner'>
🇮🇳 Discover Central & State Government Schemes using Artificial Intelligence
</div>
""",
    unsafe_allow_html=True,
)

# Stats row
num_schemes = len(schemes)
num_states = len(set(
    (s.get('eligibility_metadata') or {}).get('state', '')
    for s in schemes
    if (s.get('eligibility_metadata') or {}).get('state')
))
if num_states == 0:
    num_states = 28  # fallback: all Indian states
st.markdown(
    f"""
<div class="stats-row">
    <div class="stat-item">📊 <span class="stat-number">{num_schemes}+</span> Schemes</div>
    <div class="stat-item">🏛️ <span class="stat-number">{num_states}+</span> States</div>
    <div class="stat-item">🔍 <span class="stat-number">AI</span> Powered Search</div>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------
# --------------------------------
if "citizen_profile" not in st.session_state:
    st.session_state.citizen_profile = CitizenProfile()

# Sidebar
# --------------------------------
with st.sidebar:
    st.title("🏛️ SchemeSaarti")
    st.header("Citizen Profile")
    schema = profile_form_schema()
    selected_state = st.selectbox("State", ["Select"] + schema["state"])
    selected_caste_category = st.selectbox("Category / Caste", ["Select"] + schema["caste_category"])
    selected_gender = st.selectbox("Gender", ["Select"] + schema["gender"])
    selected_occupation = st.selectbox("Occupation", ["Select"] + schema["occupation"])
    selected_income_bracket = st.selectbox("Annual Family Income", ["Select"] + schema["income_bracket"])
    selected_has_disability = st.selectbox("Person with Disability?", ["Select"] + schema["has_disability"])
    selected_age_bracket = st.selectbox("Age Group", ["Select"] + schema["age_bracket"])

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Save Profile"):
            st.session_state.citizen_profile = CitizenProfile(
                state=selected_state if selected_state != "Select" else None,
                caste_category=selected_caste_category if selected_caste_category != "Select" else None,
                gender=selected_gender if selected_gender != "Select" else None,
                occupation=selected_occupation if selected_occupation != "Select" else None,
                income_bracket=selected_income_bracket if selected_income_bracket != "Select" else None,
                has_disability=selected_has_disability if selected_has_disability != "Select" else None,
                age_bracket=selected_age_bracket if selected_age_bracket != "Select" else None,
            )
            st.success("Profile saved!")
            st.rerun()
    with col2:
        if st.button("🗑️ Clear Profile"):
            st.session_state.citizen_profile = CitizenProfile()
            st.success("Profile cleared!")
            st.rerun()

    _p = st.session_state.citizen_profile
    if not _p.is_empty():
        st.markdown("---")
        # Profile Card with icons
        profile_items = []
        if _p.state:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>📍</span><b>State:</b> {_p.state}</div>")
        if _p.caste_category:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>🎭</span><b>Caste:</b> {_p.caste_category}</div>")
        if _p.gender:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>👤</span><b>Gender:</b> {_p.gender}</div>")
        if _p.occupation:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>💼</span><b>Occupation:</b> {_p.occupation}</div>")
        if _p.income_bracket:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>💰</span><b>Income:</b> {_p.income_bracket}</div>")
        if _p.has_disability:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>♿</span><b>Disability:</b> {_p.has_disability}</div>")
        if _p.age_bracket:
            profile_items.append(f"<div class='profile-card-item'><span class='profile-card-icon'>🎂</span><b>Age:</b> {_p.age_bracket}</div>")
        
        if profile_items:
            st.markdown(f"""<div class="profile-card">
                <div class="profile-card-title">👤 Profile Active</div>
                {''.join(profile_items)}
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.current_scheme = None
        st.session_state.current_schemes = []
        st.session_state.available_schemes = []
        st.session_state.last_sources = []
        st.session_state.show_comparison = False
        st.session_state.pending_query = None
        st.rerun()
# --------------------------------
# Chat History Initialization
# --------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_scheme" not in st.session_state:
    st.session_state.current_scheme = None
if "current_schemes" not in st.session_state:
    st.session_state.current_schemes = []
if "available_schemes" not in st.session_state:
    st.session_state.available_schemes = []
if "selected_for_compare" not in st.session_state:
    st.session_state.selected_for_compare = []
if "show_comparison" not in st.session_state:
    st.session_state.show_comparison = False
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# --------------------------------
# Gemini Setup
# --------------------------------
if not UI_ONLY_MODE:
    llm = genai.GenerativeModel("gemini-2.5-flash")


# --------------------------------
# Load Embedding Model
# --------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


embed_model = load_embedding_model()


# --------------------------------
# Load Chunks
# --------------------------------
@st.cache_data
def load_chunks():
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)


chunks = load_chunks()

# (schemes loaded earlier for stats row)


def get_scheme_details(scheme_name):
    for scheme in schemes:
        if scheme.get("scheme_name", "").lower() == scheme_name.lower():
            return scheme
    return None


# --------------------------------
# Load FAISS Index
# --------------------------------
@st.cache_resource
def load_index():
    return faiss.read_index("data/faiss_index.index")


index = load_index()


# --------------------------------
# Display Previous Messages
# --------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "<div" in str(message["content"]):
            st.markdown(message["content"], unsafe_allow_html=True)
        else:
            st.write(message["content"])


# --------------------------------
# Welcome Screen (when no messages yet)
# --------------------------------
if not st.session_state.messages:
    st.markdown("""
<div class="welcome-card">
    <div class="welcome-title">Welcome to SchemeSaarti 🏛️</div>
    <div class="welcome-subtitle">Discover government welfare schemes tailored for you. Click a category below to search:</div>
</div>
""", unsafe_allow_html=True)

    suggestions = [
        ("🎓 Scholarships", "scholarship"),
        ("💰 Financial Assistance", "financial assistance"),
        ("🏠 Housing Schemes", "housing schemes"),
        ("👴 Pension Schemes", "pension schemes"),
        ("👨‍🌾 Farmer Subsidies", "farmer subsidy"),
        ("🏦 Loans & Credit", "loan schemes"),
        ("♿ Disability Support", "disability schemes"),
        ("👩 Women Empowerment", "women empowerment"),
    ]

    col1, col2, col3, col4 = st.columns(4)
    cols = [col1, col2, col3, col4]
    for i, (label, query) in enumerate(suggestions):
        with cols[i % 4]:
            if st.button(label, key=f"chip_{i}", use_container_width=True):
                st.session_state.pending_query = query
                st.rerun()


# --------------------------------
# User Input
# --------------------------------
question = st.chat_input("Ask about government schemes...")

# Check for pending query from suggestion chip clicks
if not question and st.session_state.get("pending_query"):
    question = st.session_state.pending_query
    st.session_state.pending_query = None

if question:
    with st.chat_message("user"):
        st.write(question)

    st.session_state.messages.append({"role": "user", "content": question})
    
    # Show loading spinner while searching
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching for relevant schemes..."):
            pass  # Spinner will show while processing

    # ----------------------------
    # Build Conversation History
    # ----------------------------
    history = ""
    for msg in st.session_state.messages[-4:]:
        history += f"{msg['role']}: {msg['content']}\n"

    question_lower = question.lower()

    followup_words = [
        "it",
        "its",
        "this",
        "that",
        "eligibility",
        "eligible",
        "benefits",
        "benefit",
        "apply",
        "application",
        "documents",
        "document",
        "criteria",
        "required",
        "process",
    ]
    question_words = re.findall(r"\b\w+\b", question_lower)

    # Check if user mentions a specific scheme name from previous results
    matched_scheme_name = None
    if st.session_state.current_schemes:
        for scheme_name in st.session_state.current_schemes:
            if scheme_name and scheme_name.lower() in question_lower:
                matched_scheme_name = scheme_name
                break

    is_followup = (
        st.session_state.current_scheme is not None
        and (any(word in question_words for word in followup_words) or matched_scheme_name is not None)
    )

    # ----------------------------
    # Detect State (for filtering)
    # ----------------------------
    state_name = None
    known_states = ["andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh", "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka", "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland", "odisha", "punjab", "rajasthan", "sikkim", "tamil nadu", "telangana", "tripura", "uttar pradesh", "uttarakhand", "west bengal", "delhi", "jammu and kashmir", "ladakh", "puducherry", "chandigarh"]
    for s in known_states:
        if s in question_lower:
            state_name = s
            break

    # Also check profile for state
    if not state_name:
        profile_state_val = st.session_state.citizen_profile.state
        if profile_state_val:
            state_name = profile_state_val.lower()

    # ----------------------------
    # Retrieve Relevant Chunks
    # ----------------------------
    retrieved_context = ""
    sources = []
    exact_match_found = False
    retrieval_metadata = []

    if is_followup and st.session_state.current_scheme:
        # Use matched scheme name if user mentioned one, otherwise use last scheme
        followup_scheme = matched_scheme_name or st.session_state.current_scheme
        scheme = get_scheme_details(followup_scheme)
        if scheme:
            retrieved_context = json.dumps(scheme, indent=2)
            sources.append(followup_scheme)
            exact_match_found = True

    if is_followup and len(sources) == 0:
        for chunk in chunks:
            if chunk.get("scheme_name", "") in history:
                retrieved_context += chunk["text"] + "\n\n"
                sources.append(chunk.get("scheme_name", "Unknown Scheme"))
                break

    if not exact_match_found and not is_followup:
        # Merge citizen profile with question for better tag extraction
        active_profile = st.session_state.citizen_profile
        if not active_profile.is_empty():
            retrieval_query = active_profile.merge_with_query(question)
        else:
            retrieval_query = question
        extracted_tags = extract_tags(retrieval_query)
        candidate_schemes = filter_schemes_by_tags(schemes, extracted_tags)
        candidate_scheme_names = {
            c.get("scheme_name") for c in candidate_schemes if c.get("scheme_name")
        }
        candidate_chunks = [c for c in chunks if c.get("scheme_name") in candidate_scheme_names]

        # Category conflict filtering
        _prof = st.session_state.citizen_profile
        if _prof and _prof.caste_category and _prof.caste_category.lower() in CATEGORY_EXCLUDE:
            _exc = CATEGORY_EXCLUDE[_prof.caste_category.lower()]
            candidate_schemes = [s for s in candidate_schemes
                                 if not _has_conflict(s.get("tags", []), _exc)]
            candidate_scheme_names = {s.get("scheme_name") for s in candidate_schemes if s.get("scheme_name")}
            candidate_chunks = [c for c in chunks if c.get("scheme_name") in candidate_scheme_names]

        # ── Occupation-intent penalty ──
        # If profile has an occupation, penalize schemes whose tags don't match that occupation.
        _prof_occ = st.session_state.citizen_profile.occupation
        if _prof_occ and _prof_occ in OCCUPATION_INTENT_TAGS:
            _intent_tags = OCCUPATION_INTENT_TAGS[_prof_occ]
            _penalized = []
            for _cs in candidate_schemes:
                _cs_tags = set(t.lower() for t in (_cs.get("tags") or []))
                _cs_name_lower = (_cs.get("scheme_name") or "").lower()
                # Check if any intent tag appears in scheme tags OR scheme name
                _match = any(it in _cs_tags or it in _cs_name_lower for it in _intent_tags)
                if not _match:
                    _penalized.append(_cs.get("scheme_name"))
            # Remove non-matching schemes from candidates (hard filter for occupation)
            if _penalized:
                candidate_schemes = [s for s in candidate_schemes if s.get("scheme_name") not in _penalized]
                candidate_scheme_names = {s.get("scheme_name") for s in candidate_schemes if s.get("scheme_name")}
                candidate_chunks = [c for c in chunks if c.get("scheme_name") in candidate_scheme_names]

        if state_name:
            candidate_chunks = [
                c
                for c in candidate_chunks
                if state_name in c.get("scheme_name", "").lower()
                    or state_name in c.get("text", "").lower()
            ]

        if not extracted_tags:
            filtered_chunks = chunks
            if state_name:
                filtered_chunks = [
                    c
                    for c in chunks
                    if state_name in c.get("scheme_name", "").lower()
                    or state_name in c.get("text", "").lower()
                ]
            if not filtered_chunks:
                filtered_chunks = chunks

            query_embedding = embed_model.encode([question], convert_to_numpy=True)
            _fb_chunks = filtered_chunks if filtered_chunks else chunks
            results_fb, meta_fb = hybrid_search(question, candidate_chunks=_fb_chunks, top_k=5)
            retrieval_metadata = meta_fb
            for _r in results_fb[:5]:
                retrieved_context += _r["text"] + "\n\n"
                sources.append(_r.get("scheme_name", "Unknown Scheme"))
            if results_fb:
                st.session_state.current_scheme = results_fb[0].get("scheme_name", st.session_state.current_scheme)
                st.session_state.current_schemes = [r.get("scheme_name") for r in results_fb[:5] if r.get("scheme_name")]
        else:
            if len(candidate_schemes) == 0 or len(candidate_chunks) == 0:
                # Apply category filtering to fallback too
                _prof_fb = st.session_state.citizen_profile
                fallback_chunks = chunks
                if _prof_fb and _prof_fb.caste_category and _prof_fb.caste_category.lower() in CATEGORY_EXCLUDE:
                    _exc_fb = CATEGORY_EXCLUDE[_prof_fb.caste_category.lower()]
                    fallback_chunks = [c for c in fallback_chunks
                                       if not _has_conflict(c.get("tags", []), _exc_fb)]
                if state_name:
                    fallback_chunks = [
                        c
                        for c in fallback_chunks
                        if state_name in c.get("scheme_name", "").lower()
                    or state_name in c.get("text", "").lower()
                    ]
                if not fallback_chunks:
                    fallback_chunks = chunks

                results_fb2, meta_fb2 = hybrid_search(question, candidate_chunks=fallback_chunks, top_k=5)
                retrieval_metadata = meta_fb2
                for _r2 in results_fb2[:5]:
                    retrieved_context += _r2["text"] + "\n\n"
                    sources.append(_r2.get("scheme_name", "Unknown Scheme"))
                if results_fb2:
                    st.session_state.current_scheme = results_fb2[0].get("scheme_name", st.session_state.current_scheme)
                    st.session_state.current_schemes = [r.get("scheme_name") for r in results_fb2[:5] if r.get("scheme_name")]
            else:
                results, retrieval_metadata = hybrid_search(
                    question,
                    candidate_chunks=candidate_chunks,
                    top_k=5,
                )

                if retrieval_metadata:

                    def _rank_key(item: dict) -> tuple:
                        has_keyword = bool(item.get("reason"))
                        state_match = True
                        if state_name:
                            text_meta = str(item.get("metadata", {})).lower()
                            state_match = state_name in text_meta if text_meta else True
                        sim = item.get("similarity_score")
                        sim_val = sim if sim is not None else -1.0
                        return (
                            1 if has_keyword else 0,
                            1 if state_match else 0,
                            sim_val,
                        )

                    sorted_items = sorted(retrieval_metadata, key=_rank_key, reverse=True)
                else:
                    sorted_items = []

                if sorted_items:
                    use_results = []
                    ordered_names = [
                        it.get("scheme_name") for it in sorted_items if it.get("scheme_name")
                    ]
                    for r in results:
                        if r.get("scheme_name") in ordered_names:
                            use_results.append(r)
                    if not use_results:
                        use_results = results
                else:
                    use_results = results

                retrieved_context = ""
                sources = []
                top_k = 5
                for chunk in use_results[:top_k]:
                    retrieved_context += chunk["text"] + "\n\n"
                    sources.append(chunk.get("scheme_name", "Unknown Scheme"))

                if use_results:
                    st.session_state.current_scheme = use_results[0].get(
                        "scheme_name", st.session_state.current_scheme
                    )
                    st.session_state.current_schemes = [r.get("scheme_name") for r in use_results[:5] if r.get("scheme_name")]

    # ----------------------------
    # Eligibility checking
    # ----------------------------
    profile = extract_profile(question) or {}
    profile_triggers = {"widow", "ex_serviceman", "student", "caste", "senior_citizen", "disability", "farmer", "woman"}
    _elig_kw = ["eligible", "eligibility", "can i apply", "am i", "do i qualify",
                 "qualification", "criteria", "requirement", "who can apply",
                 "benefits for", "scheme for me", "what schemes am i"]
    has_eligibility_intent = any(kw in question_lower for kw in _elig_kw)


    if has_eligibility_intent and isinstance(profile, dict) and any(k in profile_triggers for k in profile.keys()):
        eligible_schemes = get_eligible_schemes(profile, schemes)

        unique_schemes = {}
        for scheme in eligible_schemes or []:
            unique_schemes[scheme.get("scheme_name", "")] = scheme

        # Keep rule-based eligible schemes (do not display immediately).
        matched_schemes = list(unique_schemes.values())[:5]

        matched_conditions = []
        if profile.get("widow"):
            matched_conditions.append("Widow")
        if profile.get("ex_serviceman"):
            matched_conditions.append("Ex-serviceman")
        if profile.get("student"):
            matched_conditions.append("Student")
        if profile.get("farmer"):
            matched_conditions.append("Farmer")
        if profile.get("caste"):
            matched_conditions.append(profile["caste"])

        # Hybrid scoring per scheme
        scored_schemes = []
        for scheme in matched_schemes:
            scheme_name = scheme.get("scheme_name", "")
            scheme_chunks = [
                c for c in chunks if c.get("scheme_name", "") == scheme_name
            ]

            # If no chunks exist for the scheme, fall back to rule-based placement
            if not scheme_chunks:
                scheme["eligibility_score"] = 1.0
                scheme["similarity_score"] = 0.0
                scheme["bm25_score"] = 0.0
                scheme["final_score"] = 0.5
                scheme["method"] = "Hybrid (Eligibility + FAISS + BM25)"
                scored_schemes.append(scheme)
                continue

            results, retrieval_metadata = hybrid_search(
                question,
                candidate_chunks=scheme_chunks,
                top_k=1,
            )

            eligibility_score = 1.0
            similarity_score = 0.0
            bm25_score = 0.0

            if retrieval_metadata:
                similarity_score = float(retrieval_metadata[0].get("similarity_score", 0) or 0)
                bm25_score = float(retrieval_metadata[0].get("bm25_score", 0) or 0)
            elif results:
                similarity_score = float(results[0].get("similarity_score", 0) or 0)
                bm25_score = float(results[0].get("bm25_score", 0) or 0)

            normalized_bm25 = min(bm25_score / 10, 1.0)
            final_score = (
                0.5 * eligibility_score
                + 0.3 * similarity_score
                + 0.2 * normalized_bm25
            )

            # ── Income evaluation ──
            _profile = st.session_state.citizen_profile
            _scheme_text = (scheme.get("eligibility", "") or "") + " " + (scheme.get("description", "") or "")
            _income_eval = evaluate_income_eligibility(_profile.income_bracket, _scheme_text)
            scheme["income_status"] = _income_eval["status"]
            scheme["income_reason"] = _income_eval["reason"]
            scheme["scheme_income_limit"] = _income_eval["scheme_income_limit"]

            # Adjust final_score based on income_status
            _inc_st = _income_eval["status"]
            if _inc_st == INCOME_NO_MATCH:
                final_score *= 0.5
            elif _inc_st == INCOME_MATCH:
                final_score = min(final_score * 1.05, 1.0)
            # UNKNOWN / NOT_SPECIFIED → no change

            scheme["eligibility_score"] = eligibility_score
            scheme["similarity_score"] = similarity_score
            scheme["bm25_score"] = bm25_score
            scheme["final_score"] = final_score
            scheme["method"] = "Hybrid (Eligibility + FAISS + BM25)"

            scored_schemes.append(scheme)

        matched_schemes = sorted(
            scored_schemes,
            key=lambda x: x.get("final_score", 0),
            reverse=True,
        )[:5]

        with st.expander("🔍 Why these schemes were retrieved"):
            if not matched_schemes:
                st.write("No matching eligibility schemes found.")
            else:
                for scheme in matched_schemes:
                    final_score = float(scheme.get("final_score", 0) or 0)
                    similarity_score = float(scheme.get("similarity_score", 0) or 0)
                    bm25_score = float(scheme.get("bm25_score", 0) or 0)
                    confidence = "Low 🔴"
                    if final_score >= 0.80:
                        confidence = "High 🟢"
                    elif final_score >= 0.60:
                        confidence = "Medium 🟡"

                    # Income status for conditions
                    _inc_status = scheme.get("income_status", INCOME_NOT_SPECIFIED)
                    _scheme_conditions = []
                    if profile.get("widow"):
                        _scheme_conditions.append("Widow")
                    if profile.get("ex_serviceman"):
                        _scheme_conditions.append("Ex-serviceman")
                    if profile.get("student"):
                        _scheme_conditions.append("Student")
                    if profile.get("farmer"):
                        _scheme_conditions.append("Farmer")
                    if profile.get("caste"):
                        _scheme_conditions.append(profile["caste"])
                    if _inc_status == INCOME_MATCH:
                        _scheme_conditions.append("Income requirement satisfied")
                    elif _inc_status == INCOME_NO_MATCH:
                        _scheme_conditions.append("Income requirement not satisfied")
                    elif _inc_status == INCOME_UNKNOWN:
                        _scheme_conditions.append("Income eligibility uncertain")

                    _cond_html = ''.join(f"<span class='why-reason-item'>✓ {c}</span>" for c in _scheme_conditions)
                    _inc_html = ''
                    if _inc_status == INCOME_MATCH:
                        _inc_html = "<span class='why-income-ok'>✓ Satisfied</span>"
                    elif _inc_status == INCOME_NO_MATCH:
                        _inc_html = "<span class='why-income-bad'>✗ Not satisfied</span>"
                    elif _inc_status == INCOME_UNKNOWN:
                        _inc_html = f"<span class='why-income-unk'>⚠ Cannot be confirmed</span> <small style='color:#94a3b8'>({scheme.get('income_reason','')})</small>"
                    else:
                        _inc_html = "<span style='color:#94a3b8'>Not specified</span>"

                    _tags = scheme.get('tags', [])
                    _tags_html = ''.join(f"<span class='why-tag'>{t}</span>" for t in _tags[:6]) if _tags else ''
                    _tags_section = f"<div class='why-tags'>{_tags_html}</div>" if _tags_html else ''

                    _conf_color = '#34d399' if '🟢' in confidence else ('#fbbf24' if '🟡' in confidence else '#f87171')

                    _card = f"""<div class="why-scheme-card">
                        <div class="why-scheme-name">🏛️ {scheme.get('scheme_name','N/A')}</div>
                        <div class="why-score-row">
                            <span class="why-badge badge-method">⚙️ Hybrid</span>
                            <span class="why-badge badge-sim">📐 Sim: {round(similarity_score, 3)}</span>
                            <span class="why-badge badge-bm25">🔤 BM25: {round(bm25_score, 2)}</span>
                            <span class="why-badge badge-final">🎯 Final: {round(final_score, 3)}</span>
                            <span class="why-badge" style="background:rgba({_conf_color[4:] if _conf_color.startswith('#') else '0,0,0'},0.15);color:{_conf_color};border:1px solid {_conf_color}40">{_conf}</span>
                        </div>
                        <div style="margin-top:8px;font-size:0.85rem;color:#94a3b8">
                            <b style="color:#cbd5e1">Income:</b> {_inc_html}
                        </div>
                        <div class="why-reasons" style="margin-top:6px">
                            <span style="font-size:0.8rem;color:#94a3b8"><b>Matched:</b></span> {_cond_html}
                        </div>
                        {_tags_section}
                    </div>"""
                    _card_full = f'<div style="background:linear-gradient(135deg, #2563eb, #7c3aed);padding:16px;border-radius:12px;margin:8px 0">{_card}</div>'
                    import streamlit.components.v1 as components
                    components.html(_card_full, height=None, scrolling=True)


        with st.chat_message("assistant"):
            if len(matched_schemes) == 0:
                st.write("No schemes matched the provided eligibility profile.")
            else:
                eligibility_prompt = f"""
You are a government scheme assistant.

User Profile:
{profile}

Matched Schemes:
{matched_schemes}

Return the answer in EXACTLY this format:

You may be eligible for:

1. Scheme Name
Reason: ...

2. Scheme Name
Reason: ...

3. Scheme Name
Reason: ...

Rules:
- Mention each scheme only once.
- Do not repeat sections.
- Do not repeat the heading.
- Maximum one paragraph per scheme.
- Return a single consolidated answer.
"""

                try:
                    if UI_ONLY_MODE:
                        eligibility_answer = "Matched Schemes:\n\n" + "\n".join(
                            f"- {s.get('scheme_name', 'N/A')}" for s in matched_schemes
                        )
                    else:
                        response = llm.generate_content(eligibility_prompt)
                        eligibility_answer = response.text
                except ResourceExhausted:
                    st.warning("Gemini quota exhausted. Showing retrieved schemes only.")
                    eligibility_answer = (
                        "Matched Schemes:\n\n" + "\n".join(
                            f"- {s['scheme_name']}" for s in matched_schemes
                        )
                    )
                except Exception:
                    eligibility_answer = "Matched Schemes:\n\n" + "\n".join(
                        f"- {s['scheme_name']}" for s in matched_schemes
                    )

                st.markdown(eligibility_answer, unsafe_allow_html=True)

        st.stop()

    # ----------------------------
    # Main chatbot response
    # ----------------------------
    st.session_state.last_sources = list(dict.fromkeys(sources))
    retrieved_chunks_context = retrieved_context.strip()

    prompt = f"""
You are SchemeSaarti, an AI assistant for Indian Government Schemes.

User Question:
{question}

Retrieved Schemes:
{retrieved_context}

Instructions:

1. Answer ONLY using the retrieved schemes.

2. If one or more schemes are relevant, explain them.

For each scheme provide:
- Scheme Name
- Purpose
- Who can apply
- Benefits

3. If information is partial, still provide the best answer possible.

4. Say:
'I could not find sufficient information in the retrieved schemes.'
ONLY if none of the retrieved schemes are relevant.

Provide the answer in simple language.
"""

    if not retrieved_chunks_context:
        answer = "I could not find any relevant schemes."
    else:
        if UI_ONLY_MODE:
            # Check if this is a follow-up (single scheme detail)
            _is_followup_response = is_followup and len(set(sources)) == 1

            if _is_followup_response:
                # Show full scheme details for follow-up
                _fu_source = list(set(sources))[0]
                _fu_scheme = get_scheme_details(_fu_source)
                if _fu_scheme:
                    _fu_ministry = _fu_scheme.get("ministry", "N/A") or "N/A"
                    _fu_desc = _fu_scheme.get("description", "") or "N/A"
                    _fu_benefits = _fu_scheme.get("benefits", "") or "N/A"
                    _fu_eligibility = _fu_scheme.get("eligibility", "") or "N/A"
                    _fu_application = _fu_scheme.get("application_process", "") or ""
                    _fu_tags = _fu_scheme.get("tags", [])

                    # Income status for follow-up scheme
                    _fu_income_html = ""
                    _profile_fu = st.session_state.citizen_profile
                    if not _profile_fu.is_empty() and _profile_fu.income_bracket:
                        _fu_inc_text = (_fu_scheme.get("eligibility", "") or "") + " " + (_fu_scheme.get("description", "") or "")
                        _fu_inc_eval = evaluate_income_eligibility(_profile_fu.income_bracket, _fu_inc_text)
                        _fu_inc_st = _fu_inc_eval["status"]
                        if _fu_inc_st == INCOME_MATCH:
                            _fu_income_html = "<br><span class='income-match'>✓ Income: Satisfied</span>"
                        elif _fu_inc_st == INCOME_NO_MATCH:
                            _fu_income_html = "<br><span class='income-no-match'>✗ Income: Not satisfied</span>"
                        elif _fu_inc_st == INCOME_UNKNOWN:
                            _fu_income_html = "<br><span class='income-unknown'>⚠ Income: Cannot be confirmed</span>"
                        else:
                            _fu_income_html = "<br><span class='income-not-specified'>Income: Not specified</span>"

                    _fu_tags_html = ""
                    if _fu_tags:
                        _fu_tags_html = "<br><b>Tags:</b> " + ", ".join(str(t) for t in _fu_tags)

                    answer = f"""<div class="scheme-card" style="border-left-color: #10b981;">
                        <div class="scheme-card-title">🏛️ {_fu_source}</div>
                        <div class="scheme-card-desc"><b>🏢 Ministry:</b> {_fu_ministry}</div>
                        <div class="scheme-card-desc" style="margin-top:8px;"><b>📝 Description:</b><br>{_fu_desc}</div>
                        <div class="scheme-card-desc" style="margin-top:8px;"><b>🎁 Benefits:</b><br>{_fu_benefits}</div>
                        <div class="scheme-card-desc" style="margin-top:8px;"><b>✅ Eligibility:</b><br>{_fu_eligibility}</div>
                        {_fu_income_html}
                        {_fu_tags_html}
                    </div>"""
                    if _fu_application:
                        answer += f"""<div class="scheme-card" style="border-left-color: #8b5cf6;">
                            <div class="scheme-card-title">📋 Application Process</div>
                            <div class="scheme-card-desc">{_fu_application}</div>
                        </div>"""
                    st.session_state.available_schemes = [_fu_source]
                else:
                    answer = f"<div class='scheme-card'><div class='scheme-card-title'>🏛️ {_fu_source}</div></div>"
                    st.session_state.available_schemes = [_fu_source]
            else:
                # Normal search results - show scheme cards
                scheme_cards_html = "<div style='margin-bottom: 16px;'><b>📋 Relevant schemes found:</b></div>"
                _compare_schemes = []
                for ui, usource in enumerate(set(sources), 1):
                    uscheme = get_scheme_details(usource)
                    if uscheme:
                        udesc = uscheme.get("description", "")
                        ushort = udesc[:150] + "..." if len(udesc) > 150 else udesc
                        _compare_schemes.append(usource)
                        scheme_cards_html += f"""<div class="scheme-card">
                            <div class="scheme-card-title">🏛️ {ui}. {usource}</div>
                            <div class="scheme-card-desc">{ushort}</div>
                        </div>"""
                st.session_state.available_schemes = _compare_schemes
                answer = scheme_cards_html
            _use_html = True
        else:
            try:
                response = llm.generate_content(prompt)
                answer = response.text
                # Set available schemes for comparison even in LLM mode
                _llm_schemes = list(dict.fromkeys(sources))
                st.session_state.available_schemes = _llm_schemes
                # Wrap LLM response in styled container
                answer = f"""<div class="llm-response">
                    <div class="llm-header">🏛️ SchemeSaarti — Your Personalized Recommendations</div>
                    {answer}
                </div>"""
                _use_html = True
            except ResourceExhausted:
                st.warning("Gemini API quota exhausted. Showing retrieved schemes only.")
                # Fallback to scheme cards (same as UI_ONLY_MODE)
                _is_followup_fb = is_followup and len(set(sources)) == 1
                if _is_followup_fb:
                    _fu_source = list(set(sources))[0]
                    _fu_scheme = get_scheme_details(_fu_source)
                    if _fu_scheme:
                        _fu_desc = _fu_scheme.get("description", "") or "N/A"
                        _fu_benefits = _fu_scheme.get("benefits", "") or "N/A"
                        _fu_eligibility = _fu_scheme.get("eligibility", "") or "N/A"
                        answer = f"""<div class="scheme-card" style="border-left-color: #10b981;">
                            <div class="scheme-card-title">🏛️ {_fu_source}</div>
                            <div class="scheme-card-desc"><b>📝 Description:</b><br>{_fu_desc}</div>
                            <div class="scheme-card-desc" style="margin-top:8px;"><b>🎁 Benefits:</b><br>{_fu_benefits}</div>
                            <div class="scheme-card-desc" style="margin-top:8px;"><b>✅ Eligibility:</b><br>{_fu_eligibility}</div>
                        </div>"""
                        st.session_state.available_schemes = [_fu_source]
                    else:
                        answer = f"<div class='scheme-card'><div class='scheme-card-title'>🏛️ {_fu_source}</div></div>"
                        st.session_state.available_schemes = [_fu_source]
                else:
                    scheme_cards_html = "<div style='margin-bottom: 16px;'><b>📋 Relevant schemes found:</b></div>"
                    _compare_schemes = []
                    for ui, usource in enumerate(set(sources), 1):
                        uscheme = get_scheme_details(usource)
                        if uscheme:
                            udesc = uscheme.get("description", "") or ""
                            ushort = udesc[:150] + "..." if len(udesc) > 150 else udesc
                            _compare_schemes.append(usource)
                            scheme_cards_html += f"""<div class="scheme-card">
                                <div class="scheme-card-title">🏛️ {ui}. {usource}</div>
                                <div class="scheme-card-desc">{ushort}</div>
                            </div>"""
                    st.session_state.available_schemes = _compare_schemes
                    answer = scheme_cards_html
                _use_html = True
            except Exception:
                st.warning("Error generating AI response. Showing retrieved schemes only.")
                _compare_schemes_fb = []
                scheme_cards_fb = "<div style='margin-bottom: 16px;'><b>📋 Relevant schemes found:</b></div>"
                for ui, usource in enumerate(set(sources), 1):
                    uscheme = get_scheme_details(usource)
                    if uscheme:
                        udesc = uscheme.get("description", "") or ""
                        ushort = udesc[:150] + "..." if len(udesc) > 150 else udesc
                        _compare_schemes_fb.append(usource)
                        scheme_cards_fb += f"""<div class="scheme-card">
                            <div class="scheme-card-title">🏛️ {ui}. {usource}</div>
                            <div class="scheme-card-desc">{ushort}</div>
                        </div>"""
                st.session_state.available_schemes = _compare_schemes_fb
                answer = scheme_cards_fb
                _use_html = True

# ─ PDF Generation for Scheme Download ──────────────────────────────────────
def generate_scheme_pdf(scheme_data):
    """Generate a clean PDF for a single scheme."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(30, 58, 95)
    scheme_name = scheme_data.get("scheme_name", "Government Scheme")
    pdf.multi_cell(0, 10, scheme_name, align="C")
    pdf.ln(5)

    # Line separator
    pdf.set_draw_color(100, 126, 234)
    pdf.set_line_width(0.8)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(8)

    def add_section(title, content):
        if not content or str(content).strip() in ("N/A", "Not Available", "", "None"):
            return
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(100, 126, 234)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        safe_content = str(content).encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 6, safe_content[:2000])
        pdf.ln(4)

    # Sections
    add_section("Ministry / Department", scheme_data.get("ministry", ""))
    add_section("Description", scheme_data.get("description", ""))
    add_section("Eligibility", scheme_data.get("eligibility", ""))
    add_section("Benefits", scheme_data.get("benefits", ""))
    add_section("Application Process", scheme_data.get("application_process", ""))

    # Tags
    tags = scheme_data.get("tags", [])
    if tags:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(100, 126, 234)
        pdf.cell(0, 8, "Tags", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        pdf.multi_cell(0, 6, ", ".join(str(t) for t in tags))
        pdf.ln(4)

    # Footer
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 6, "Generated by SchemeSaarti - AI Powered Government Scheme Discovery Portal", align="C")

    return bytes(pdf.output())


if 'answer' in dir():
    with st.chat_message("assistant"):
        if '_use_html' in dir() and _use_html:
            st.markdown(answer, unsafe_allow_html=True)
        else:
            st.write(answer)

        # Download buttons for retrieved schemes
        _dl_schemes = list(dict.fromkeys(sources))
        if _dl_schemes and len(_dl_schemes) > 0 and len(_dl_schemes) <= 6:
            st.markdown("<div style='margin-top:8px;margin-bottom:4px'><b>📥 Download Scheme Details as PDF:</b></div>", unsafe_allow_html=True)
            _dl_cols = st.columns(min(len(_dl_schemes), 3))
            for _di, _dscheme_name in enumerate(_dl_schemes):
                _dscheme_data = get_scheme_details(_dscheme_name)
                if _dscheme_data:
                    _pdf_bytes = generate_scheme_pdf(_dscheme_data)
                    _safe_name = re.sub(r'[^a-zA-Z0-9 ]', '', _dscheme_name)[:50].strip().replace(' ', '_')
                    with _dl_cols[_di % 3]:
                        st.download_button(
                            label=f"📥 {_dscheme_name[:35]}{'...' if len(_dscheme_name) > 35 else ''}",
                            data=_pdf_bytes,
                            file_name=f"{_safe_name}.pdf",
                            mime="application/pdf",
                            key=f"dl_pdf_{_di}"
                        )

        # Scoring display for main retrieval path
        if retrieval_metadata:
            with st.expander("🔍 Why these schemes were retrieved"):
                for _meta in retrieval_metadata:
                    _sim = _meta.get("similarity_score")
                    _bm = _meta.get("bm25_score")
                    _method = _meta.get("retrieval_method", "Hybrid")
                    _rank = _meta.get("rank", "?")
                    _reasons = _meta.get("reason", [])

                    _sim_val = _sim if _sim is not None else 0
                    _bm_val = _bm if _bm is not None else 0
                    _norm_bm = min(_bm_val / 10, 1.0) if _bm_val > 0 else 0
                    _final = 0.6 * max(_sim_val, 0) + 0.4 * _norm_bm

                    # Apply income scoring adjustment
                    _profile_inc = st.session_state.citizen_profile
                    _sch_name_check = _meta.get('scheme_name', '')
                    _sch_data_check = None
                    if _sch_name_check:
                        for _sc in schemes:
                            if _sc.get('scheme_name', '') == _sch_name_check:
                                _sch_data_check = _sc
                                break
                    _inc_st = None
                    if _sch_data_check and not _profile_inc.is_empty():
                        _inc_txt = (_sch_data_check.get('eligibility', '') or '') + ' ' + (_sch_data_check.get('description', '') or '')
                        _inc_ev = evaluate_income_eligibility(_profile_inc.income_bracket, _inc_txt)
                        _inc_st = _inc_ev['status']
                        if _inc_st == INCOME_NO_MATCH:
                            _final *= 0.5
                        elif _inc_st == INCOME_MATCH:
                            _final = min(_final * 1.05, 1.0)

                    if _final >= 0.80:
                        _conf = "High 🟢"
                    elif _final >= 0.60:
                        _conf = "Medium 🟡"
                    else:
                        _conf = "Low 🔴"
                    _reasons_html = ''.join(f'<span class="why-reason-item">✓ {r}</span>' for r in _reasons) if _reasons else ''
                    _inc_html = ''
                    if _inc_st == INCOME_MATCH:
                        _inc_html = '<span class="why-income-ok">✓ Satisfied</span>'
                    elif _inc_st == INCOME_NO_MATCH:
                        _inc_html = '<span class="why-income-bad">✗ Not satisfied</span>'
                    elif _inc_st == INCOME_UNKNOWN:
                        _inc_html = '<span class="why-income-unk">⚠ Unknown</span>'
                    elif _inc_st is not None:
                        _inc_html = '<span style="color:#94a3b8">Not specified</span>'

                    _tags = (_sch_data_check or {}).get('tags', [])
                    _tags_html = ''.join(f'<span class="why-tag">{t}</span>' for t in _tags[:6]) if _tags else ''
                    _tags_section = f'<div class="why-tags">{_tags_html}</div>' if _tags_html else ''

                    _conf_color = '#34d399' if '🟢' in _conf else ('#fbbf24' if '🟡' in _conf else '#f87171')


                    _inc_section = f'<div style="margin-top:6px;font-size:0.85rem"><b style="color:#cbd5e1">Income:</b> {_inc_html}</div>' if _inc_html else ''
                    _reasons_section = f'<div class="why-reasons" style="margin-top:6px"><span style="font-size:0.8rem;color:#94a3b8"><b>Reasons:</b></span> {_reasons_html}</div>' if _reasons_html else ''

                    _card = f"""<div class="why-scheme-card">
                        <div class="why-scheme-name">🏛️ {_meta.get('scheme_name', 'N/A')}</div>
                        <div class="why-score-row">
                            <span class="why-badge badge-method">⚙️ {_method}</span>
                            <span class="why-badge badge-rank">🏅 Rank #{_rank}</span>
                            <span class="why-badge badge-sim">📐 Sim: {_sim_val:.3f}</span>
                            <span class="why-badge badge-bm25">🔤 BM25: {_bm_val:.2f}</span>
                            <span class="why-badge badge-final">🎯 Final: {_final:.3f}</span>
                            <span class="why-badge" style="background:{_conf_color}20;color:{_conf_color};border:1px solid {_conf_color}40">{_conf}</span>
                        </div>
                        {_inc_section}
                        {_reasons_section}
                        {_tags_section}
                    </div>"""
                    _card_full = f'<div style="background:linear-gradient(135deg, #2563eb, #7c3aed);padding:16px;border-radius:12px;margin:8px 0">{_card}</div>'
                    import streamlit.components.v1 as components
                    components.html(_card_full, height=None, scrolling=True)


    st.session_state.messages.append({"role": "assistant", "content": answer})


# ─ Helpers for the scheme comparison table (display-only, no retrieval logic) ──
_COMPARE_STATES = ["andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh", "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka", "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland", "odisha", "punjab", "rajasthan", "sikkim", "tamil nadu", "telangana", "tripura", "uttar pradesh", "uttarakhand", "west bengal", "delhi", "jammu and kashmir", "ladakh", "puducherry", "chandigarh"]

def _cmp_clean(value):
    """Return None for empty / placeholder ministry-style values."""
    if value is None:
        return None
    v = str(value).strip()
    if not v or v.lower() in ("not available", "n/a", "na", "none", "nil"):
        return None
    return v

def _cmp_title(name):
    words = []
    for w in name.split():
        words.append(w.lower() if w.lower() in ("and", "of") else w.capitalize())
    return " ".join(words)

def _scheme_state(scheme):
    em = scheme.get("eligibility_metadata") or {}
    s = _cmp_clean(em.get("state"))
    if s:
        return _cmp_title(s)
    blob = " ".join([str(scheme.get("scheme_name", "")), str(scheme.get("description", "")), str(scheme.get("eligibility", ""))]).lower()
    for name in sorted(_COMPARE_STATES, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", blob):
            return _cmp_title(name)
    return None

def _scheme_category(scheme):
    em = scheme.get("eligibility_metadata") or {}
    c = _cmp_clean(em.get("caste"))
    if c:
        mapping = {"SC": "Scheduled Caste (SC)", "ST": "Scheduled Tribe (ST)", "OBC": "Other Backward Classes (OBC)", "SCHEDULED CASTE": "Scheduled Caste (SC)", "SCHEDULED TRIBE": "Scheduled Tribe (ST)"}
        return mapping.get(str(c).strip().upper(), str(c))
    labels = ["Scheduled Caste", "Scheduled Tribe", "Other Backward Class", "OBC", "Minority", "VJNT", "Nomadic Tribe", "Denotified", "EWS"]
    tags = [str(t) for t in (scheme.get("tags") or [])]
    for lab in labels:
        for t in tags:
            if lab.lower() in t.lower():
                return t if lab != "OBC" else "Other Backward Classes (OBC)"
    text = (" " + str(scheme.get("eligibility", "")) + " " + str(scheme.get("description", ""))).lower()
    for lab in ["scheduled caste", "scheduled tribe", "other backward classes?", "obc", "minorit"]:
        if re.search(r"\b" + lab, text):
            return {"scheduled caste": "Scheduled Caste (SC)", "scheduled tribe": "Scheduled Tribe (ST)", "other backward classes?": "Other Backward Classes (OBC)", "obc": "Other Backward Classes (OBC)", "minorit": "Minority"}.get(lab, lab.title())
    return None

def _fmt_inr(n):
    try:
        n = int(round(float(n)))
    except Exception:
        return None
    s = str(n)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while rest:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    return ",".join(groups) + "," + last3

def _scheme_income_limit(scheme):
    text = (str(scheme.get("eligibility", "")) or "") + " " + (str(scheme.get("description", "")) or "")
    req = extract_income_requirement(text)
    amt = None
    limit_type = None
    if req and req.get("amount") is not None:
        amt = req["amount"]
        limit_type = req.get("type")
    if amt is None:
        # Display-only fallback: an amount in ₹/Rs that appears near both the
        # word "income" and a cap keyword (exceed/less than/up to/limit...).
        low = text.lower()
        for m in re.finditer(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)(?:\s*lakhs?)?", low):
            win = low[max(0, m.start() - 150):min(len(low), m.end() + 60)]
            if re.search(r"\bincome\b", win) and re.search(r"\b(?:exceed|exceeding|exceeds|less than|below|up to|upto|within|limit|ceiling)\b", win):
                from eligibility import parse_income_amount
                amt = parse_income_amount(m.group(0))
                limit_type = "max"
                break
    if amt is None:
        return None
    amt_str = _fmt_inr(amt)
    if amt_str is None:
        return None
    if limit_type == "min":
        return "At least ₹" + amt_str
    if limit_type == "max":
        return "Up to ₹" + amt_str
    return "₹" + amt_str


def _clean_display(value):
    """Remove HTML entities and stray markup from display-only strings."""
    import html as _html
    v = _html.unescape(str(value))
    v = re.sub(r"&[a-zA-Z]+;?", "&", v)
    v = re.sub(r"\s+", " ", v).strip(" ,.;")
    return v or None


def _scheme_department(scheme):
    m = _cmp_clean(scheme.get("ministry"))
    if m:
        return _clean_display(m)
    text = str(scheme.get("description", ""))
    m = re.search(r"\b(?:Department|Dept\.?|Ministry|Directorate?)\s+of\s+[A-Za-z0-9&;.,()'\- ]+?(?=\s*,?\s*(?:Government|Govt)(?:\s+of)?[A-Z]|\n|\.\s|$)", text)
    if m:
        out = re.sub(r"\s+", " ", m.group(0)).strip(" ,.;")
        if out:
            return _clean_display(out)
    return None


# ────────────────────────────────
# Compare Schemes + Scheme Explorer (top level: also runs on the rerun
# triggered by "Compare Selected" when there is no new chat message)
# ────────────────────────────────
_avail_cmp = st.session_state.available_schemes or []
if len(_avail_cmp) >= 2:
    with st.form(key="compare_form", clear_on_submit=False):
        st.markdown("**📊 Compare Schemes** — select 2-3 from the schemes above:")
        _cmp_opts = _avail_cmp[:5]
        _cmp_picked = st.multiselect("Pick schemes to compare", options=_cmp_opts, default=[], key="cmp_form_picked")
        _cmp_submitted = st.form_submit_button("📊 Compare Selected")
        if _cmp_submitted and len(_cmp_picked) >= 2:
            st.session_state.selected_for_compare = _cmp_picked
            st.session_state.show_comparison = True
        elif _cmp_submitted:
            st.warning("Select at least 2 schemes to compare")

if st.session_state.show_comparison and len(st.session_state.selected_for_compare or []) >= 2:
    st.markdown("---")
    st.markdown("### 📊 Scheme Comparison")

    compare_html = '<table class="compare-table">'
    compare_html += '<tr><th>Feature</th>'
    for scheme_name in st.session_state.selected_for_compare:
        compare_html += f'<th>{scheme_name}</th>'
    compare_html += '</tr>'

    comparison_features = [
        ('🏢 Ministry', 'ministry'),
        ('📍 State', 'state'),
        ('🎭 Category', 'category'),
        ('💰 Income Limit', 'income_limit'),
        ('🎁 Benefits', 'benefits'),
        ('✅ Eligibility', 'eligibility'),
    ]

    for feature_name, feature_key in comparison_features:
        compare_html += f'<tr><td class="feature-label"><b>{feature_name}</b></td>'
        for scheme_name in st.session_state.selected_for_compare:
            scheme_data = get_scheme_details(scheme_name)
            if scheme_data:
                if feature_key == 'ministry':
                    value = _scheme_department(scheme_data) or '—'
                elif feature_key == 'state':
                    value = _scheme_state(scheme_data) or '—'
                elif feature_key == 'category':
                    value = _scheme_category(scheme_data) or '—'
                elif feature_key == 'income_limit':
                    value = _scheme_income_limit(scheme_data) or 'Not specified'
                    _profile = st.session_state.citizen_profile
                    if not _profile.is_empty() and _profile.income_bracket:
                        _inc_text = (scheme_data.get('eligibility', '') or '') + ' ' + (scheme_data.get('description', '') or '')
                        _inc_eval = evaluate_income_eligibility(_profile.income_bracket, _inc_text)
                        _inc_st = _inc_eval['status']
                        if _inc_st == INCOME_MATCH:
                            value = f'{value} <span class="compare-badge compare-eligible">✓ Satisfied</span>'
                        elif _inc_st == INCOME_NO_MATCH:
                            value = f'{value} <span class="compare-badge compare-not-eligible">✗ Not Satisfied</span>'
                        elif _inc_st == INCOME_UNKNOWN:
                            value = f'{value} <span class="compare-badge compare-unknown">⚠ Unknown</span>'
                else:
                    value = scheme_data.get(feature_key, '') or '—'
                compare_html += f'<td>{value}</td>'
            else:
                compare_html += '<td>N/A</td>'
        compare_html += '</tr>'

    compare_html += '</table>'
    st.markdown(compare_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🎯 Recommendation")
    best_scheme = None
    best_score = -1
    for scheme_name in st.session_state.selected_for_compare:
        scheme_data = get_scheme_details(scheme_name)
        if scheme_data:
            _profile = st.session_state.citizen_profile
            if not _profile.is_empty():
                _inc_text = (scheme_data.get('eligibility', '') or '') + ' ' + (scheme_data.get('description', '') or '')
                _inc_eval = evaluate_income_eligibility(_profile.income_bracket, _inc_text)
                _inc_st = _inc_eval['status']
                if _inc_st == INCOME_MATCH:
                    score = 1.0
                elif _inc_st == INCOME_UNKNOWN:
                    score = 0.5
                else:
                    score = 0.0
                if score > best_score:
                    best_score = score
                    best_scheme = scheme_name

    if best_scheme:
        st.success(f"**Best for your profile:** {best_scheme}")
    else:
        st.info("Select schemes to see recommendation")

    st.session_state.show_comparison = False

st.subheader("📂 Scheme Explorer")
for source in st.session_state.last_sources:
    scheme = get_scheme_details(source)
    if scheme:
        with st.expander(f"🏛️ {source}"):
            st.markdown(f"### 🏢 Ministry\n\n{scheme.get('ministry', 'N/A')}")
            st.markdown(
                f"### 📝 Description\n\n{scheme.get('description', 'N/A')}"
            )
            st.markdown(f"### 🎁 Benefits\n\n{scheme.get('benefits', 'N/A')}")
            st.markdown(
                f"### ✅ Eligibility\n\n{scheme.get('eligibility', 'N/A')}"
            )

            application_process = scheme.get("application_process", "")
            if application_process:
                st.markdown(
                    f"### 📋 Application Process\n\n{application_process}"
                )

            tags = scheme.get("tags", [])
            if tags:
                st.markdown("### 🏷️ Tags")
                st.write(", ".join(tags))
