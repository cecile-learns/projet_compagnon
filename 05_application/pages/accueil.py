# =============================================================================
# 05_application/pages/accueil.py : page d'accueil (page d'entrée de l'application)
# =============================================================================
# Ce que fait la page : poser le sujet en 2 à 3 minutes d'oral, avant les pages détaillées.
# Même trame que les autres pages : un message clé (« À retenir »), puis des questions dans l'ordre
# où le public se les pose :
#   1. Pourquoi ce projet ?               le besoin de l'acheteur, un marché qui a changé de régime
#   2. Quelle question avons-nous posée ? la question de recherche et la référence à battre
#   3. Qu'avons-nous trouvé ?             la réponse en deux temps : non pour le territoire, oui pour le bien
#   4. Comment lire l'application ?       le parcours des pages, puis le périmètre (menu repliable)
# Contenu repris du rapport final : résumé exécutif, partie I (1.1 à 1.5, tableau 1), 3.8 et 6.1.
#
# Données lues : aucune. La page s'affiche sans le dossier donnees/.
# Règles de l'application : aucune couleur ni police ici (thème commun), seulement les fonctions de commun_app.

import streamlit as st

from commun_app import entete


# -----------------------------------------------------------------------------
# 0. Petites fonctions (mêmes conventions que les pages Modélisation et Développements futurs)
# -----------------------------------------------------------------------------
def cle(titre, sous_titre=None):
    """Le message à retenir de la page."""
    with st.container(border=True):
        st.caption("À RETENIR")
        st.markdown("### " + titre)
        if sous_titre:
            st.write(sous_titre)


def question(numero, titre):
    st.caption("QUESTION " + str(numero))
    st.subheader(titre)


def carte(titre, texte, legende=None, badge=None, couleur_badge="gray"):
    with st.container(border=True, height="stretch"):
        if badge:
            st.badge(badge, color=couleur_badge)
        st.markdown("**" + titre + "**")
        st.write(texte)
        if legende:
            st.caption(legende)


# (chemin, titre, icône)
PAGES = [
    ("pages/eda.py", "Exploration des données", "📊"),
    ("pages/modelisation.py", "Modélisation", "📈"),
    ("pages/outil.py", "Estimer un bien", "🏠"),
    ("pages/futurs.py", "Développements futurs", "🧭"),
]

entete("Compagnon Immobilier", "Estimer le prix d'un logement à partir des ventes réelles")

st.write("Acheter un logement est souvent la plus grosse dépense d'une vie. L'acheteur se demande **combien coûte "
         "un bien** dans le territoire qui l'intéresse, et **si ce prix va monter ou baisser**. Les prix réellement "
         "payés sont publics (DVF+), mais ils décrivent le passé.")

with st.container(border=True):
    st.caption("NOTRE QUESTION")
    st.markdown("### Peut-on prévoir le prix au m² d'un territoire l'année suivante mieux qu'en reconduisant "
                "celui de l'année précédente ?")

colonnes = st.columns(len(PAGES))
for colonne, (chemin, titre, icone) in zip(colonnes, PAGES):
    colonne.page_link(chemin, label=titre, icon=icone)

st.caption("Christian BAYILI · Théophyle CHEVET · Cécile NAUDET · Gabrielle RICHERT · Mentor : Romain LESIEUR  ·  "
           "LIORA, bootcamp Data Scientist, novembre 2026")