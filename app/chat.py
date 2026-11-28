"""Chat seul, en page plein écran (le même que l'onglet « Chat » de streamlit_app.py).

    streamlit run app/chat.py --server.address localhost
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interface
import onglet_chat  # noqa: E402

st.set_page_config(page_title="Chat RFE antibioprophylaxie", page_icon="💬", layout="wide")
interface.appliquer_style()
onglet_chat.afficher()
