"""phenorank interactive demo.

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py

Research prototype for education. Not a diagnostic device.
"""

from __future__ import annotations

import html
import os

import numpy as np
import streamlit as st

from phenorank.data import load_kb
from phenorank.mapping import PhenotypeMapper
from phenorank.rankers import build_rankers, prepare_query

DATA_DIR = os.environ.get("PHENORANK_DATA", "data")
EXAMPLE = ["Developmental delay", "Intellectual disability", "Feeding difficulties", "Hypotonia", "Seizures",
           "Speech delay"]
METHODS = {  # key -> (plain-English name, one-line explanation)
    "resnik": ("Ontology match", "Gives partial credit for related symptoms (e.g. febrile seizure ≈ seizure)."),
    "ic_overlap": ("Exact match, rarity-weighted", "Counts identical symptoms; rare symptoms count more."),
    "lr": ("Probabilistic", "Uses how often each symptom occurs in a disease, and absent symptoms."),
    "resnik_bma": ("Two-way ontology match", "Also penalises disease features the patient doesn't have."),
    "simgic": ("Profile similarity", "Compares the whole symptom profile, favouring small diseases."),
    "overlap": ("Exact match, simple count", "Counts identical symptoms; every symptom counts equally."),
}

st.set_page_config(page_title="phenorank · rare disease ranking", page_icon="🧬", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1200px;}
h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0 !important;}
.sub {color: #6b7280; font-size: 0.95rem; margin: 0.25rem 0 1.5rem 0;}
.card {border: 1px solid #e5e7eb; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; background: #fff;}
.card.top {border-color: #257de0; box-shadow: 0 1px 6px rgba(37,125,224,0.12);}
.row {display: flex; align-items: baseline; gap: 12px;}
.rank {font-weight: 700; font-size: 1.1rem; color: #9ca3af; min-width: 2rem;}
.card.top .rank {color: #257de0;}
.name {font-weight: 600; font-size: 1rem; color: #111827; flex: 1;}
.name a {color: inherit; text-decoration: none;}
.name a:hover {text-decoration: underline;}
.oid {color: #9ca3af; font-size: 0.8rem; font-family: ui-monospace, monospace;}
.bar {height: 4px; background: #f3f4f6; border-radius: 4px; margin: 8px 0 8px 2.75rem;}
.bar > div {height: 4px; background: #257de0; border-radius: 4px;}
.chips {margin-left: 2.75rem; line-height: 2;}
.chip {display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: 0.8rem; margin: 0 4px 0 0;
       border: 1px solid #e5e7eb; color: #6b7280; background: #f9fafb;}
.chip.hit {border-color: #a7e3cf; background: #e9f8f2; color: #046c4e;}
.chip.part {border-color: #fde3a7; background: #fff8e6; color: #8a5a00;}
.chip.neg {border-color: #f8c7c7; background: #fdf0f0; color: #9b1c1c;}
.legend {color: #6b7280; font-size: 0.8rem; margin: -4px 0 12px 0;}
.spec {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; margin: 2px 4px 2px 0;}
.spec.low {background: #f3f4f6; color: #6b7280;}
.spec.mid {background: #eaf2fd; color: #1d5fae;}
.spec.high {background: #1d5fae; color: #fff;}
.note {color: #9ca3af; font-size: 0.8rem; margin-top: 2rem; border-top: 1px solid #f3f4f6; padding-top: 0.75rem;}
</style>
.stMultiSelect [data-baseweb="select"] > div {max-height: none !important; height: auto !important;}
.stMultiSelect [data-baseweb="select"] > div > div:first-child {flex-wrap: wrap !important; overflow: visible !important;}
.stMultiSelect [data-baseweb="tag"] {max-width: 100% !important;}
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Loading the Human Phenotype Ontology…")
def resources():
    kb = load_kb(DATA_DIR)
    mapper = PhenotypeMapper(kb.ontology)
    terms = np.flatnonzero(kb.phenotype_mask).tolist()
    terms.remove(kb.ontology.index["HP:0000118"])
    terms.sort(key=lambda t: kb.ontology.names[t].lower())
    return kb, mapper, build_rankers(kb, list(METHODS)), terms


kb, mapper, rankers, ALL_TERMS = resources()
onto = kb.ontology


def name(t: int) -> str:
    return onto.names[t]


def text_to_terms(lines: list[str]) -> tuple[list[int], list[str]]:
    found, missed = [], []
    for line in lines:
        hits = mapper.map(line, n=1)
        if hits:
            found.append(onto.index[hits[0].term_id])
        else:
            missed.append(line)
    return found, missed


if "symptoms" not in st.session_state:
    st.session_state.symptoms = text_to_terms(EXAMPLE)[0]
    st.session_state.absent = []


def add_pasted():
    lines = [x.strip() for x in st.session_state.pasted.replace(",", "\n").splitlines() if x.strip()]
    found, missed = text_to_terms(lines)
    st.session_state.symptoms = list(dict.fromkeys(st.session_state.symptoms + found))
    st.session_state.missed = missed
    st.session_state.pasted = ""


def clear_all():
    st.session_state.symptoms, st.session_state.absent = [], []


# ------------------------------------------------------------------ header
st.markdown("# 🧬 Rare disease ranking from symptoms")
st.markdown(f"<div class='sub'>Compares a patient's features with {kb.n_diseases:,} OMIM diseases using the "
            f"Human Phenotype Ontology ({onto.version.split('/')[-1]}). Research prototype, not for clinical "
            "use.</div>", unsafe_allow_html=True)

left, right = st.columns([5, 7], gap="large")

# ------------------------------------------------------------------ inputs
with left:
    st.markdown("#### Patient symptoms")
    st.multiselect("Search and add symptoms", ALL_TERMS, key="symptoms", format_func=name,
                   placeholder="Type to search, e.g. microcephaly", label_visibility="collapsed")
    with st.expander("Paste a list of symptoms instead"):
        st.text_area("One per line or comma-separated", key="pasted", height=100,
                     placeholder="floppy baby\nwide-spaced eyes\nabsent corpus callosum")
        c1, c2 = st.columns(2)
        c1.button("Add to list", on_click=add_pasted, use_container_width=True)
        c2.button("Clear all symptoms", on_click=clear_all, use_container_width=True)
        if st.session_state.get("missed"):
            st.caption("Couldn't match: " + ", ".join(st.session_state.missed))
    with st.expander("Symptoms the patient does NOT have (optional)"):
        st.multiselect("Absent symptoms", ALL_TERMS, key="absent", format_func=name,
                       placeholder="Type to search", label_visibility="collapsed")
        st.caption("Only the *Probabilistic* method uses these. Our benchmark found that case reports mostly "
                   "mention absent features when they were expected, so use with care.")

    st.markdown("#### Method")
    method = st.radio("Method", list(METHODS), format_func=lambda m: METHODS[m][0],
                      label_visibility="collapsed")
    st.caption(METHODS[method][1])
    top_n = st.select_slider("Number of results", [5, 10, 20, 30, 50], value=10)

q = prepare_query(kb, st.session_state.symptoms, st.session_state.absent)

with left:
    if q.observed:
        st.markdown("#### How specific are these symptoms?")
        chips = []
        for t in sorted(q.observed, key=lambda t: kb.ic[t]):
            n_dis = int(kb.term_count[t])
            level = "low" if kb.ic[t] < 2.5 else ("mid" if kb.ic[t] < 5 else "high")
            chips.append(f"<span class='spec {level}' title='seen in {n_dis:,} diseases'>"
                         f"{html.escape(name(t))} · {n_dis:,}</span>")
        st.markdown(" ".join(chips), unsafe_allow_html=True)
        st.caption("Number = how many diseases have the symptom. Darker = more specific = more useful.")
        for w in q.warnings:
            if "redundant" in w:
                st.caption(f"ℹ️ {w} (a more specific symptom in the list already covers it).")

# ------------------------------------------------------------------ results
ranker = rankers[method]


def chips_for(d: int) -> str:
    rows = ranker.explain(q, d)
    prof = kb.profiles[d]
    out = []
    for t, row in zip(q.observed + q.excluded, rows):
        label = html.escape(name(t))
        c = row.get("contribution", 0.0)
        if row.get("type") == "excluded":
            cls = "neg" if c < 0 else ""
            out.append(f"<span class='chip {cls}'>not {label}</span>")
            continue
        if t in prof:
            cls = "hit"
        elif method in ("resnik", "resnik_bma", "simgic", "lr") and c > (kb.ic[t] * 0.5 if method != "lr" else 0):
            cls = "part"
            via = row.get("via_disease_term") or row.get("most_specific_shared") or ""
            if via and via != "-":
                label += f" ≈ {html.escape(via.split(' ', 1)[1])}"
        else:
            cls = ""
        out.append(f"<span class='chip {cls}'>{label}</span>")
    return " ".join(out)


with right:
    st.markdown("#### Ranked candidates")
    if not q.observed:
        st.info("Add at least one symptom on the left to see ranked diseases.")
        st.stop()
    scores = ranker.score(q)
    top = scores.max()
    n_tied = int(np.sum(np.abs(scores - top) <= 1e-9 * max(1.0, abs(top))))
    if n_tied > 1:
        st.warning(f"**{n_tied:,} diseases tie for first place.** These symptoms are too common to tell them "
                   "apart. Adding one or two specific features usually helps more than adding common ones.")
    st.markdown("<div class='legend'><span class='chip hit'>exact match</span>"
                "<span class='chip part'>related match</span><span class='chip'>not matched</span></div>",
                unsafe_allow_html=True)
    order = np.argsort(-scores, kind="stable")[:top_n]
    lo = min(scores.min(), 0.0)
    for i, d in enumerate(order):
        did = kb.disease_ids[d]
        num = did.split(":")[1]
        width = 100 * (scores[d] - lo) / (top - lo) if top > lo else 0
        st.markdown(f"""
<div class="card {'top' if i == 0 else ''}">
  <div class="row"><span class="rank">{i + 1}</span>
    <span class="name"><a href="https://omim.org/entry/{num}" target="_blank">{html.escape(kb.disease_names[d])}</a></span>
    <span class="oid">{did}</span></div>
  <div class="bar"><div style="width:{width:.0f}%"></div></div>
  <div class="chips">{chips_for(d)}</div>
</div>""", unsafe_allow_html=True)
    st.markdown("<div class='note'>Bar = score relative to the top candidate. Disease names link to OMIM. "
                "See results/BENCHMARK.md for how accurate each method is on published patient cases.</div>",
                unsafe_allow_html=True)
