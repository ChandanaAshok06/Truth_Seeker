"""Truth Seeker web app.  Usage: streamlit run fake_news_app.py"""
import json
import os

import joblib
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder, SentenceTransformer, util

import verification as v
from text_utils import remove_source_marks, validate_input

load_dotenv()
st.set_page_config(page_title="Truth Seeker", page_icon="📰")


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    classifier = joblib.load("model/tfidf.joblib")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    nli = CrossEncoder("cross-encoder/nli-distilroberta-base")
    return classifier, embedder, nli


classifier, embedder, nli = load_models()


def similarity(claim, titles):
    vectors = embedder.encode([claim] + titles, convert_to_tensor=True)
    return util.cos_sim(vectors[0], vectors[1:])[0].tolist()


def stance(claim, title):
    # The headline is the evidence (premise); the claim is what we test.
    probabilities = nli.predict([(title, claim)], apply_softmax=True)[0]
    best = int(probabilities.argmax())
    return nli.model.config.id2label[best].lower(), float(probabilities[best])


@st.cache_data(ttl=900, show_spinner=False)
def headlines(claim):
    return v.fetch_headlines(claim, os.getenv("NEWS_API_KEY"))


# Settings come first so their values are used by this run's analysis.
with st.sidebar:
    st.header("Settings")
    min_similarity = st.slider("Minimum topic similarity", 0.0, 1.0, 0.55, 0.05)
    min_stance = st.slider("Minimum stance confidence", 0.0, 1.0, 0.70, 0.05)

st.title("📰 Truth Seeker")
st.caption("Checks a claim against live headlines. It can be wrong: open the sources.")
claim = st.text_area("News claim or headline", height=120)

if st.button("Analyze", type="primary"):
    error = validate_input(claim)
    if error:
        st.error(error)
    else:
        claim = claim.strip()
        with st.spinner("Searching and comparing..."):
            verdict, evidence = v.judge(claim, headlines(claim), similarity, stance,
                                        min_similarity, min_stance)
        show = {v.SUPPORTED: st.success, v.CONTRADICTED: st.error}.get(verdict, st.warning)
        show(verdict)

        st.subheader("Evidence")
        if not evidence:
            st.info("No sufficiently related headlines were found. That does not make the claim false.")
        for item in evidence[:5]:
            st.markdown(f"**{item['stance'].title()}** · similarity {item['similarity']:.0%}")
            st.link_button(item["title"], item["link"])

        st.subheader("Writing style (secondary signal)")
        real = classifier.predict_proba([remove_source_marks(claim)])[0][1]
        st.write(f"Resemblance to the real-news training articles: **{real:.0%}**")
        st.caption("This judges wording, not facts, so it does not change the verdict.")

with st.expander("How well does the style model do?"):
    with open("model/metrics.json") as handle:
        st.json(json.load(handle))
