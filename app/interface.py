"""Présentation commune au tableau de bord et à l'assistant."""
from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st


DEPOT = "https://github.com/akramRedjdal/rag-sfar-abp"
DATATHON = "https://datathon.sfar.org/"
# Le logo SFAR n'est pas publié (droits de la SFAR) : affiché seulement s'il est présent sur la machine.
_FICHIER_LOGO = Path(__file__).with_name("logo_sfar.png")
LOGO = b64encode(_FICHIER_LOGO.read_bytes()).decode("ascii") if _FICHIER_LOGO.exists() else None


def appliquer_style() -> None:
    st.html(Path(__file__).with_name("interface.css"))


def entete(rubrique: str, titre: str, description: str) -> None:
    st.html(
        '<header class="sfar-entete"><nav class="sfar-bandeau" aria-label="Liens du projet">'
        f'<a class="sfar-datathon" href="{DATATHON}" target="_blank" rel="noopener noreferrer">'
        + (f'<img src="data:image/png;base64,{LOGO}" alt="SFAR" width="50" height="50">' if LOGO else '') +
        'Datathon SFAR 2026</a>'
        f'<a class="sfar-depot" href="{DEPOT}" target="_blank" rel="noopener noreferrer">'
        'Dépôt GitHub <span aria-hidden="true">↗</span></a></nav>'
        '<div class="sfar-arcs" aria-hidden="true"></div>'
        f'<div class="sfar-titre"><div class="sfar-rubrique">{escape(rubrique)}</div>'
        f'<h1>{escape(titre)}</h1><p>{escape(description)}</p></div></header>'
    )
