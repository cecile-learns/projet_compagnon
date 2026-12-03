# =============================================================================
# 05_application/pages/conclusion.py : page de fin de la présentation
# =============================================================================
# En haut, les trois messages du projet ; en dessous, les livrables (code, rapports, données).
# Pour changer un message ou un lien, modifier uniquement les listes MESSAGES et LIVRABLES.
# Un lien laissé vide s'affiche comme « Lien à venir » : la page ne plante jamais.
# Aucune couleur ni police ici : tout vient du thème commun (.streamlit/config.toml).

import streamlit as st

from commun_app import entete

# (numéro, message, explication)
MESSAGES = [
    ("1", "Le territoire dit où, pas quand.",
     "Personne ne bat le prix de l'an dernier pour prévoir un territoire."),
    ("2", "Le crédit, seul signal du « quand ».",
     "C'est lui qui a corrigé l'erreur du retournement de 2024."),
    ("3", "On estime un bien, pas le marché.",
     "+6,4 % (appartements) et +7,9 % (maisons) sur la référence, et ça tient en 2026."),
]

# (icône, titre, description, texte du bouton, adresse) : repris de l'ancienne page Livrables
LIVRABLES = [
    ("💻", "Code source",
     "Dépôt GitHub : modélisation, préparation des données et application Streamlit.",
     "Ouvrir le dépôt GitHub",
     "https://github.com/cecile-learns/projet_compagnon"),
    ("📄", "Rapports",
     "Dossier Google Drive : rapport du projet (démarche, résultats et limites).",
     "Ouvrir le dossier des rapports",
     "https://drive.google.com/drive/folders/1Q7O4QokzdbNcolhAqjxGeb9QRtzDztyX"),
    ("🗂️", "Sources de données",
     "Dossier Google Drive : données utilisées par le projet (DVF+ et sources territoriales).",
     "Ouvrir le dossier des données",
     "https://drive.google.com/drive/folders/1bVlZgMTxjtoWMveHXJEsxY6LPRo6U6nZ"),
]


entete("Ce qu'il faut retenir", "Les trois messages du projet Compagnon Immobilier")

# 1. Les trois messages : un par ligne, grand numéro à gauche
for numero, message, explication in MESSAGES:
    with st.container(border=True):
        colonne_numero, colonne_texte = st.columns([1, 10], vertical_alignment="center")
        with colonne_numero:
            st.markdown("# " + numero)
        with colonne_texte:
            st.subheader(message)
            st.caption(explication)

# 2. Les livrables : côte à côte, en dessous
st.divider()
st.subheader("Livrables")
st.caption("Où trouver le code, les rapports et les données du projet")

colonnes = st.columns(3)
for colonne, (icone, titre, description, bouton, url) in zip(colonnes, LIVRABLES):
    with colonne:
        with st.container(border=True, height="stretch"):
            st.markdown("**" + icone + " " + titre + "**")
            st.write(description)
            if url:
                st.link_button(bouton, url, icon="↗️")
            else:
                st.caption("Lien à venir")