# =============================================================================
# 05_application/pages/livrables.py : où trouver le code, les rapports et les données du projet
# =============================================================================
# Pour ajouter ou changer un lien, modifier uniquement la liste RUBRIQUES ci-dessous.
# Un lien laissé vide s'affiche comme « Lien à venir » : la page ne plante jamais.

import streamlit as st

from commun_app import entete

# (icône, titre, description, texte du bouton, adresse)
RUBRIQUES = [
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


entete("Livrables", "Où trouver le code, les rapports et les données du projet")

for icone, titre, description, bouton, url in RUBRIQUES:
    with st.container(border=True):
        st.subheader(icone + " " + titre)
        st.write(description)
        if url:
            st.link_button(bouton, url, icon="↗️")
        else:
            st.caption("Lien à venir")
