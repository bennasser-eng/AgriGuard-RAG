"""AgriGuard Streamlit frontend, close to the React version, without auth."""

import time
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")


from src.orchestrator.orchestrator import Orchestrator

CULTURES = ["Toutes", "Blé", "Orge", "Maïs", "Maïs doux", "Tournesol", "Porte graine - Maïs"]

SUGGESTIONS = ["Quelle est la dose maximale de SARACEN DELTA sur orge ?", "Quels produits sont homologués sur blé, et quelles sont leurs doses maximales ?", "Quels produits sont autorisés sur maïs, et pour quels usages ?", "Quels produits sont homologués sur tournesol ?", "Quelle est la dose maximale d'AURORA 40 WG sur blé ?", "Quels produits de désherbage sont homologués sur orge ?", "Quels produits sont homologués sur maïs doux ?", "Compare les produits homologués sur blé et sur orge pour le désherbage."]


COMPLEXITY_LABELS = {"SIMPLE": "Analyse simple", "COMPLEX": "Analyse complexe", "COMPLEXE": "Analyse complexe", "HORS_CONTEXT": "Hors contexte"}

st.set_page_config(page_title="AgriGuard", page_icon="🌾", layout="wide")
st.markdown("""<style>
section[data-testid="stSidebar"] {background-color: #14532d;}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] label {color: white !important;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: #d1fae5 !important;}
section[data-testid="stSidebar"] .stButton button {background-color: white !important; border-radius: 10px; text-align: left; white-space: normal; height: auto;}
section[data-testid="stSidebar"] .stButton button p {color: #14532d !important;}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {background-color: white !important;}
section[data-testid="stSidebar"] div[data-baseweb="select"] * {color: #111827 !important;}
div[data-testid="stChatMessage"] {border-radius: 12px; padding: 4px 8px;}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def get_orchestrator():
    return Orchestrator()

orchestrator = get_orchestrator()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

with st.sidebar:
    st.title("🌾 AgriGuard")
    st.caption("Assistant phytosanitaire E-Phy")
    culture = st.selectbox("Culture", CULTURES)
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("Questions fréquentes")
    for suggestion in SUGGESTIONS:
        if st.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion

st.title("Chat AgriGuard")
st.caption("Posez une question sur les produits homologués, les doses et les usages E-Phy.")

def render_sources(sources):
    if not sources:
        return
    with st.expander("📑 Fiches officielles associées (E-Phy)"):
        for i, source in enumerate(sources, start=1):
            st.markdown(f"**[SOURCE {i}] {source.get('nom_produit', '')}** — AMM {source.get('numero_amm', '')}")
            st.markdown(f"Culture : {source.get('culture', '')} · Usage : {source.get('type_usage', '')}")
            if source.get("content"):
                st.markdown(source["content"])
            st.divider()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("complexity"):
                st.caption(f"Niveau d'analyse : {COMPLEXITY_LABELS.get(message['complexity'], message['complexity'])}")
            render_sources(message.get("sources") or [])

question = st.chat_input("Posez votre question…") or st.session_state.pending_question
st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les fiches E-Phy…"):
            result = orchestrator.answer(question, top_k=3, culture=None if culture == "Toutes" else culture.lower())
        answer = result.get("answer") or ""
        placeholder = st.empty()
        shown = ""
        for word in answer.split(" "):
            shown = f"{shown} {word}".strip()
            placeholder.markdown(shown)
            time.sleep(0.01)
        complexity = result.get("query_complexity") or ""
        if complexity:
            st.caption(f"Niveau d'analyse : {COMPLEXITY_LABELS.get(complexity, complexity)}")
        render_sources(result.get("sources") or [])
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": result.get("sources") or [], "complexity": complexity})