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


# -----------------------------------------------------------------------------
# 1. Contenu repris du rapport final
# -----------------------------------------------------------------------------
QUESTION_RECHERCHE = ("Peut-on prévoir le prix médian au m² d'un territoire l'année suivante mieux qu'en "
                      "reconduisant celui de l'année précédente ?")

# 1.1 : les trois phases du marché, France entière (titre, période, texte)
PHASES = [
    ("Stabilité", "jusqu'en 2018", "Des prix presque stables."),
    ("Hausse", "2019 à 2022", "Forte hausse, plus d'un million de ventes en 2021."),
    ("Retournement", "2023 et 2024", "Le taux des crédits passe d'environ 1,1 % à près de 3,6 % ; "
                                     "les ventes chutent, puis les prix reculent."),
]

# Tableau 1 : du besoin de l'acheteur aux réponses du projet (question, réponse, statut)
BESOIN = [
    ("Où les prix sont-ils élevés ou bas ?",
     "Carte des départements et évolution des prix depuis 2015.", "Atteint"),
    ("À quel prix des biens semblables se sont-ils vendus ?",
     "Les ventes réelles les plus ressemblantes, de 2023 à 2025, et la fourchette des prix au m² "
     "des biens équivalents du secteur.", "Atteint"),
    ("Combien vaut ce bien en 2026 ?",
     "Une estimation par un réseau de neurones appris sur les ventes passées, avec une erreur "
     "individuelle large.", "Atteint"),
    ("Le marché va-t-il monter ou baisser ?",
     "Aucune réponse : aucun modèle ne prévoit de façon répétée le prix d'un territoire mieux qu'en "
     "reconduisant celui de l'année précédente.", "Non atteint"),
]

# Résumé exécutif, couverture du rapport : chiffres clés (valeur, libellé, précision)
CHIFFRES = [
    ("9,7 M", "ventes de logements analysées", "DVF+, 2014 à 2025"),
    ("8", "sources publiques croisées", "DVF+ et sept sources sur les territoires"),
    ("1 810", "sous-bassins de vie", "France métropolitaine hors Alsace-Moselle"),
    ("+6,4 / +7,9 %", "gain sur la référence", "test 2025, appartements / maisons"),
]

# Parcours de l'application (chemin, titre, icône, ce qu'on y trouve, auteur)
PAGES = [
    ("pages/eda.py", "Exploration des données", "📊",
     "Quand le marché a changé, où les prix sont élevés, ce que cela impose au modèle.", "Christian"),
    ("pages/modelisation.py", "Modélisation", "📈",
     "Le modèle retenu, H7v4 : ce qu'il fait, sa fiabilité, ce qu'on peut en conclure.", "Cécile"),
    ("pages/outil.py", "Estimer un bien", "🏠",
     "Le démonstrateur : prix estimé en 2026, ventes comparables et explication.", "Théophyle"),
    ("pages/futurs.py", "Développements futurs", "🧭",
     "Deux suites possibles, selon que le projet trouve ou non un client.", "Gabrielle"),
]

# 1.5 : le périmètre, en une ligne par décision (décision, ce que cela change pour l'utilisateur)
PERIMETRE = [
    ("Logement ancien vendu seul", "Ni logement neuf (VEFA), ni immeuble entier, ni lot de plusieurs logements."),
    ("France métropolitaine, hors Alsace-Moselle", "Ces trois départements sont absents de DVF+ : l'outil le dit."),
    ("Ventes DVF+ de 2014 à 2025", "Le modèle a vu une hausse, un retournement et une stabilisation, rien au-delà."),
    ("Le sous-bassin de vie, au moins 20 ventes", "Une réponse à l'échelle d'un arrondissement ou d'un secteur, "
                                                  "jamais d'une rue."),
    ("Une estimation pour 2026", "Un prix pour un bien décrit, pas une tendance du marché."),
]


# -----------------------------------------------------------------------------
# 2. Page
# -----------------------------------------------------------------------------
entete("Compagnon Immobilier", "Estimer le prix d'un logement à partir des ventes réelles")

cle("Un repère de prix pour un bien, pas une prévision du marché.",
    "Nous voulions prévoir l'évolution des prix d'un territoire : aucun modèle n'y parvient mieux que de "
    "reconduire le prix de l'an dernier. Nous savons en revanche estimer ce que vaut un bien dans son marché, "
    "et c'est de cette réponse qu'est né l'outil.")

colonnes = st.columns(len(CHIFFRES))
for colonne, (valeur, libelle, precision) in zip(colonnes, CHIFFRES):
    colonne.metric(libelle, valeur, precision, delta_color="off")

# --- 1. Pourquoi ce projet ? ------------------------------------------------
st.divider()
question(1, "Pourquoi ce projet ?")
st.write("Acheter un logement est souvent la plus grosse dépense d'une vie. L'acheteur se pose deux questions : "
         "**combien coûte un bien** dans le territoire qui l'intéresse, et **ce prix va-t-il monter, se stabiliser "
         "ou baisser** ? Les prix réellement payés sont publics (DVF+, Cerema), mais ils décrivent le passé.")
st.write("Et le passé récent trompe : de 2014 à 2025, le marché a connu trois phases. Un acheteur qui se fie à la "
         "hausse se trompe précisément au moment où le marché change.")
colonnes = st.columns(len(PHASES))
for colonne, (titre, periode, texte) in zip(colonnes, PHASES):
    with colonne:
        carte(titre, texte, badge=periode)

# --- 2. Quelle question avons-nous posée ? ----------------------------------
st.divider()
question(2, "Quelle question avons-nous posée ?")
st.info(QUESTION_RECHERCHE)
colonnes = st.columns(2)
with colonnes[0]:
    carte("La référence à battre : la prévision naïve",
          "Prix de l'année N = prix de l'année N-1. Elle est déjà très bonne : d'une année à l'autre, le lien "
          "entre les prix d'un territoire atteint 0,99. Toute amélioration se gagne sur le seul écart d'une "
          "année à l'autre.")
with colonnes[1]:
    carte("Une règle fixée avant de voir les résultats",
          "Un modèle n'est retenu que s'il réduit l'erreur d'au moins 3 %, avec un intervalle de confiance "
          "entièrement du bon côté de zéro et une taille d'effet dans le même sens, sur la majorité des années "
          "jugées (2023, 2024, 2025).")

# --- 3. Qu'avons-nous trouvé ? ----------------------------------------------
st.divider()
question(3, "Qu'avons-nous trouvé ?")
colonnes = st.columns(2)
with colonnes[0]:
    carte("Prévoir le prix d'un territoire",
          "Aucun modèle, de la régression au réseau de neurones, ne bat la référence deux années sur trois. "
          "Le prix de l'an dernier porte presque tout ; ce qui reste à prévoir est faible et dépend de facteurs "
          "que nos sources ne portent pas.",
          badge="Non", couleur_badge="gray")
with colonnes[1]:
    carte("Estimer le prix d'un bien",
          "En prévoyant chaque vente plutôt que la médiane d'un territoire, le réseau H7v4 bat la référence les "
          "trois années jugées : +6,4 % (appartements) et +7,9 % (maisons) au test 2025.",
          legende="Même ordre de gain sur les 355 781 ventes du premier semestre 2026, jamais vues par le modèle.",
          badge="Oui", couleur_badge="primary")

st.markdown("#### Ce que le projet répond à l'acheteur")
colonnes = st.columns(len(BESOIN))
for colonne, (demande, reponse, statut) in zip(colonnes, BESOIN):
    with colonne:
        carte(demande, reponse, badge=statut, couleur_badge="primary" if statut == "Atteint" else "gray")
st.caption("Rapport final, tableau 1. La dernière ligne est la limite qui conditionne tout l'usage de l'outil : "
           "l'estimation est un prix, pas une tendance.")

# --- 4. Comment lire l'application ? ----------------------------------------
st.divider()
question(4, "Comment lire l'application ?")
st.write("Les pages suivent la démarche du projet, des données à l'outil.")
colonnes = st.columns(len(PAGES))
for colonne, (chemin, titre, icone, texte, auteur) in zip(colonnes, PAGES):
    with colonne.container(border=True, height="stretch"):
        st.page_link(chemin, label=titre, icon=icone)
        st.write(texte)
        st.caption(auteur)
st.page_link("pages/livrables.py", label="Livrables : code, rapports et données du projet", icon="📦")

with st.expander("Le périmètre de l'outil"):
    for decision, consequence in PERIMETRE:
        st.markdown("- **" + decision + "** : " + consequence)
    st.caption("Rapport final, partie 1.5 : onze décisions fixent le périmètre ; les cinq qui comptent pour "
               "l'utilisateur sont reprises ici.")

st.divider()
st.caption("Christian BAYILI · Théophyle CHEVET · Cécile NAUDET · Gabrielle RICHERT · Mentor : Romain LESIEUR  ·  "
           "LIORA, bootcamp Data Scientist, novembre 2026")
