"""Streamlit demonstration of phenorank.

    pip install -e ".[app]"
    phenorank fetch-data --dest data
    streamlit run app/streamlit_app.py

For research and education only. This is not a diagnostic device.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from phenorank.data import load_kb
from phenorank.mapping import PhenotypeMapper
from phenorank.rankers import RANKERS, build_rankers, prepare_query

DATA_DIR = os.environ.get("PHENORANK_DATA", "data")
EXAMPLE = "Developmental delay\nIntellectual disability\nFeeding difficulties\nHypotonia\nSeizures\nSpeech delay"

st.set_page_config(page_title="phenorank", layout="wide")


@st.cache_resource(show_spinner="Loading HPO knowledge base…")
def resources():
    kb = load_kb(DATA_DIR)
    return kb, PhenotypeMapper(kb.ontology), build_rankers(kb)


kb, mapper, rankers = resources()
summ = kb.summary()

st.title("Phenotype-driven rare disease prioritisation")
st.caption(f"HPO {summ['hpo_version']} · annotations {summ['annotation_version']} · "
           f"{summ['n_diseases']:,} {summ['databases']} diseases. Research prototype — not for clinical use. "
           "See BENCHMARK.md for how well each method does on simulated and published cases.")

left, right = st.columns([1, 2])
with left:
    text = st.text_area("Observed phenotypes (one per line, free text or HP: ids)", EXAMPLE, height=180)
    excl = st.text_area("Phenotypes explicitly absent (optional)", "", height=80)
    method = st.selectbox("Ranking method", list(RANKERS), index=list(RANKERS).index("resnik"),
                          format_func=lambda m: f"{m} — {RANKERS[m].description}")
    top_n = st.slider("Show top", 5, 50, 15)


def map_block(lines: list[str], key: str) -> list[str]:
    chosen = []
    for i, line in enumerate(lines):
        hits = mapper.map(line, n=5)
        if not hits:
            st.warning(f"No HPO match for “{line}”")
            continue
        opts = [f"{h.term_id} {h.term_name}" + ("" if h.method != "fuzzy" else f"  (fuzzy {h.score:.2f})")
                for h in hits]
        pick = st.selectbox(f"“{line}”", opts, key=f"{key}{i}")
        chosen.append(pick.split()[0])
    return chosen


with left:
    st.subheader("HPO mapping")
    st.caption("Exact matches are preselected; fuzzy matches are flagged — check them.")
    obs_lines = [x.strip() for x in text.splitlines() if x.strip()]
    exc_lines = [x.strip() for x in excl.splitlines() if x.strip()]
    obs_ids = map_block(obs_lines, "o")
    exc_ids = map_block(exc_lines, "e") if exc_lines else []

q = prepare_query(kb, obs_ids, exc_ids)
ranker = rankers[method]
with right:
    for w in q.warnings:
        st.info(w)
    if not q.observed:
        st.stop()
    if exc_ids and not ranker.uses_excluded:
        st.info(f"{method} ignores excluded phenotypes; only the likelihood-ratio method uses them.")
    st.subheader("Query informativeness")
    st.dataframe(pd.DataFrame({
        "term": [kb.ontology.label(t) for t in q.observed],
        "IC (nats)": [round(float(kb.ic[t]), 2) for t in q.observed],
        "diseases implying it": [int(kb.term_count[t]) for t in q.observed],
    }), hide_index=True, use_container_width=True)
    scores = ranker.score(q)
    res = pd.DataFrame(ranker.rank(q, top_n))
    n_tied = int((abs(scores - scores.max()) < 1e-9).sum())
    if n_tied > 1:
        st.warning(f"{n_tied} diseases tie for the top score: these phenotypes are too nonspecific to "
                   "discriminate. Add more specific features.")
    st.subheader("Ranked candidates")
    st.dataframe(res, hide_index=True, use_container_width=True)
    pick = st.selectbox("Explain a candidate", res["disease_id"] + " " + res["disease_name"])
    d = kb.dindex[pick.split()[0]]
    st.dataframe(pd.DataFrame(ranker.explain(q, d)), hide_index=True, use_container_width=True)
