"""
Frontend Streamlit pour l'API Air Paradis - Analyse de Sentiment
"""
import streamlit as st
import requests

# Configuration
API_URL = "https://air-paradis-sentiment-pierre-13db3741ee3c.herokuapp.com"

# Page config
st.set_page_config(
    page_title="Air Paradis - Détection Bad Buzz",
    page_icon="✈️",
    layout="centered"
)

# Session state pour le feedback
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# Header
st.title("✈️ Air Paradis - Analyse de Sentiment")
st.markdown("Détectez les **bad buzz** dans les tweets grâce au modèle LSTM + FastText")

st.divider()

# Input
st.subheader("Entrez un texte à analyser")
text_input = st.text_area(
    "Tweet ou message",
    placeholder="Ex: The flight was cancelled and nobody helped us...",
    height=100
)

# Bouton d'analyse
if st.button("🔍 Analyser le sentiment", type="primary"):
    if text_input.strip():
        with st.spinner("Analyse en cours..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"text": text_input},
                    timeout=30
                )

                if response.status_code == 200:
                    result = response.json()
                    st.session_state.last_prediction = result

                    # Affichage du résultat
                    st.divider()

                    col1, col2 = st.columns(2)

                    with col1:
                        if result["prediction"] == 0:
                            st.error("🚨 **NÉGATIF** - Bad Buzz détecté!")
                        else:
                            st.success("✅ **POSITIF**")

                    with col2:
                        st.metric("Confiance", f"{result['confidence']*100:.1f}%")

                    # Probabilités détaillées
                    st.subheader("Probabilités")
                    col3, col4 = st.columns(2)

                    with col3:
                        st.progress(result["probabilities"]["negatif"])
                        st.caption(f"Négatif: {result['probabilities']['negatif']*100:.1f}%")

                    with col4:
                        st.progress(result["probabilities"]["positif"])
                        st.caption(f"Positif: {result['probabilities']['positif']*100:.1f}%")

                else:
                    st.error(f"Erreur API: {response.status_code}")

            except requests.exceptions.Timeout:
                st.error("Timeout - L'API met trop de temps à répondre")
            except requests.exceptions.ConnectionError:
                st.error("Impossible de se connecter à l'API")
            except Exception as e:
                st.error(f"Erreur: {str(e)}")
    else:
        st.warning("Veuillez entrer un texte à analyser")

# Section feedback
if st.session_state.last_prediction:
    st.divider()
    st.subheader("La prédiction est-elle correcte ?")

    pred = st.session_state.last_prediction

    col_yes, col_no = st.columns(2)

    with col_yes:
        if st.button("Oui", use_container_width=True):
            st.success("Merci !")
            st.session_state.last_prediction = None
            st.rerun()

    with col_no:
        if st.button("Non", use_container_width=True):
            correct_sentiment = 1 if pred["prediction"] == 0 else 0
            try:
                requests.post(
                    f"{API_URL}/feedback",
                    json={
                        "text": pred["text"],
                        "predicted_sentiment": pred["prediction"],
                        "correct_sentiment": correct_sentiment
                    },
                    timeout=10
                )
                st.warning("Feedback enregistre dans Azure Application Insights")
            except Exception as e:
                st.error(f"Erreur: {str(e)}")
            st.session_state.last_prediction = None
            st.rerun()

# Footer
st.divider()
st.caption("Modèle: LSTM Bidirectionnel + FastText | API: Heroku | Monitoring: Azure Application Insights")
