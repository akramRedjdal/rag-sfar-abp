"""Graphiques Altair de l'application (palette validée : bleu marine éclairci + corail SFAR pour la méthode retenue)."""
from __future__ import annotations

import altair as alt
import pandas as pd

BLEU = "#4A5BA8"      # toutes les méthodes
CORAIL = "#EA4E36"    # méthode retenue
JUSTE, FAUX, ABST = "#0aac23", "#dc3c3d", "#9AA3B5"   # statuts : toujours avec libellé (légende + infobulle)
RAMPE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96"]  # séquentiel, une teinte
TEXTE, TEXTE2, GRILLE = "#1E2633", "#5B6475", "#E3E7EE"


def _style(ch: alt.Chart) -> alt.Chart:
    return (ch.configure_view(strokeWidth=0)
              .configure_axis(labelColor=TEXTE2, titleColor=TEXTE2, gridColor=GRILLE, domainColor=GRILLE,
                              tickColor=GRILLE, labelFontSize=12, titleFontSize=12, labelLimit=320)
              .configure_legend(labelColor=TEXTE, titleColor=TEXTE2, orient="top", labelFontSize=12)
              .configure_title(color=TEXTE, fontSize=14, anchor="start"))


def barres(df: pd.DataFrame, valeur: str, titre_valeur: str, etiquette: str = "libelle", infos: list | None = None,
           domaine=(0, 1)) -> alt.Chart:
    """Barres horizontales, une par méthode, la méthode retenue en corail. `valeur` entre 0 et 1."""
    d = df.copy()
    d["statut"] = d["retenu"].map({True: "méthode retenue", False: "autre méthode"})
    d["_txt"] = (d[valeur] * 100).round().astype("Int64").astype(str) + " %"
    ordre = d.sort_values(valeur, ascending=False)[etiquette].tolist()
    base = alt.Chart(d).encode(
        y=alt.Y(f"{etiquette}:N", sort=ordre, title=None),
        x=alt.X(f"{valeur}:Q", title=titre_valeur, axis=alt.Axis(format="%", tickCount=5),
                scale=alt.Scale(domain=[domaine[0], domaine[1] * 1.1], nice=False)),
    )
    tooltip = [alt.Tooltip(f"{etiquette}:N", title="Méthode"), alt.Tooltip(f"{valeur}:Q", title=titre_valeur, format=".0%")]
    tooltip += infos or []
    b = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.62}).encode(
        color=alt.Color("statut:N", scale=alt.Scale(domain=["méthode retenue", "autre méthode"], range=[CORAIL, BLEU]),
                        legend=alt.Legend(title=None)),
        tooltip=tooltip)
    t = base.mark_text(align="left", dx=6, color=TEXTE, fontSize=12).encode(text="_txt:N")
    return _style((b + t).properties(height=max(120, 42 * len(d))))


def carte(df: pd.DataFrame, x: str, y: str, valeur: str, titre_valeur: str, n: str | None = None,
          ordre_x=None, ordre_y=None) -> alt.Chart:
    """Carte de chaleur séquentielle (une teinte), valeur affichée dans chaque case."""
    d = df.copy()
    d["_txt"] = (d[valeur] * 100).round().astype("Int64").astype(str) + " %"
    d["_clair"] = d[valeur] < 0.6
    tooltip = [alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{valeur}:Q", title=titre_valeur, format=".0%")]
    if n:
        tooltip.append(alt.Tooltip(f"{n}:Q", title="Questions"))
    base = alt.Chart(d).encode(
        x=alt.X(f"{x}:N", title=None, sort=ordre_x, axis=alt.Axis(labelAngle=-30, orient="top")),
        y=alt.Y(f"{y}:N", title=None, sort=ordre_y))
    r = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color(f"{valeur}:Q", title=titre_valeur, scale=alt.Scale(range=RAMPE, domain=[0, 1]),
                        legend=alt.Legend(format="%", orient="right")),
        tooltip=tooltip)
    t = base.mark_text(fontSize=12).encode(
        text="_txt:N", color=alt.condition("datum._clair", alt.value(TEXTE), alt.value("white")))
    return _style((r + t).properties(height=max(160, 34 * d[y].nunique())))


def empile(df: pd.DataFrame, etiquette: str = "libelle") -> alt.Chart:
    """Barres empilées juste / faux / abstention (en nombre de cas), une par méthode."""
    ordre = ["juste", "abstention", "faux"]
    d = df.melt(id_vars=[etiquette, "n"], value_vars=ordre, var_name="verdict", value_name="cas")
    d["_ordre"] = d["verdict"].map({k: i for i, k in enumerate(ordre)})
    ch = alt.Chart(d).mark_bar(height={"band": 0.62}, stroke="white", strokeWidth=2).encode(
        y=alt.Y(f"{etiquette}:N", title=None, sort=df.sort_values("juste", ascending=False)[etiquette].tolist()),
        x=alt.X("cas:Q", title="Nombre de cas", stack="zero"),
        color=alt.Color("verdict:N", scale=alt.Scale(domain=ordre, range=[JUSTE, ABST, FAUX]),
                        legend=alt.Legend(title=None)),
        order=alt.Order("_ordre:Q"),
        tooltip=[alt.Tooltip(f"{etiquette}:N", title="Méthode"), alt.Tooltip("verdict:N"), alt.Tooltip("cas:Q"),
                 alt.Tooltip("n:Q", title="Total")])
    return _style(ch.properties(height=max(120, 42 * df[etiquette].nunique())))


def nuage(df: pd.DataFrame, x: str, y: str, titre_x: str, titre_y: str, infos: list) -> alt.Chart:
    """Nuage de points : une méthode par point, la méthode retenue en corail."""
    d = df.copy()
    d["statut"] = d["retenu"].map({True: "méthode retenue", False: "autre méthode"})
    ch = alt.Chart(d).mark_circle(size=110, opacity=0.9, stroke="white", strokeWidth=2).encode(
        x=alt.X(f"{x}:Q", title=titre_x, axis=alt.Axis(format="%"), scale=alt.Scale(zero=False, padding=12)),
        y=alt.Y(f"{y}:Q", title=titre_y, axis=alt.Axis(format="%"), scale=alt.Scale(zero=False, padding=12)),
        color=alt.Color("statut:N", scale=alt.Scale(domain=["méthode retenue", "autre méthode"], range=[CORAIL, BLEU]),
                        legend=alt.Legend(title=None)),
        tooltip=infos + [alt.Tooltip(f"{x}:Q", title=titre_x, format=".0%"),
                         alt.Tooltip(f"{y}:Q", title=titre_y, format=".0%")])
    return _style(ch.properties(height=380))
