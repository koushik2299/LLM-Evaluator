# streamlit_app.py
import streamlit as st
import re
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# Utility: basic text processing
# ------------------------------

STOPWORDS = set("""a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does doesn't doing don't down
during each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours  ourselves out over own same shan't she she'd
she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd
they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's
when when's where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())

def sentences(text:str):
    s = re.split(r'(?<=[.!?])\s+', text.strip())
    s = [x for x in s if len(x.strip())>0]
    return s if s else [text.strip()]

def words(text:str):
    w = re.findall(r"[A-Za-z']+", text.lower())
    return w

def syllable_count(word:str):
    word = word.lower()
    if len(word) <= 3:
        return 1
    word = re.sub(r'(?<=\w)es$', '', word)
    word = re.sub(r'(?<=\w)ed$', '', word)
    if word.endswith('e'):
        word = word[:-1]
    groups = re.findall(r'[aeiouy]+', word)
    return max(1, len(groups))

def flesch_kincaid(text:str):
    w = words(text)
    s = sentences(text)
    if len(w)==0:
        return {"fk_grade": 0.0, "flesch_reading_ease": 0.0, "w_per_sent": 0.0, "syll_per_word": 0.0}
    syllables = sum(syllable_count(t) for t in w)
    w_per_s = len(w) / max(1, len(s))
    syll_per_w = syllables / len(w)
    fre = 206.835 - 1.015 * w_per_s - 84.6 * syll_per_w
    fk = 0.39 * w_per_s + 11.8 * syll_per_w - 15.59
    return {
        "fk_grade": round(fk,2),
        "flesch_reading_ease": round(fre,2),
        "w_per_sent": round(w_per_s,2),
        "syll_per_word": round(syll_per_w,2)
    }

def jaccard_overlap(a_tokens, b_tokens):
    a = set(t for t in a_tokens if t not in STOPWORDS)
    b = set(t for t in b_tokens if t not in STOPWORDS)
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))

def keyword_coverage(output:str, keywords:list):
    if not keywords:
        return np.nan
    out_tokens = words(output)
    found = 0
    for kw in keywords:
        kw_tokens = words(kw)
        if jaccard_overlap(out_tokens, kw_tokens) >= 0.25:
            found += 1
    return round(found / len(keywords), 3)

def engagement_score(text:str):
    t = text.lower()
    cues = {
        "you/your": len(re.findall(r'\b(you|your|you\'re|you’ll)\b', t)),
        "imagine": t.count("imagine"),
        "let’s": t.count("let’s") + t.count("lets "),
        "like/as": len(re.findall(r'\b(like|as if)\b', t)),
        "questions": t.count("?"),
        "exclaim": t.count("!"),
        "examples": len(re.findall(r'for example|for instance|e\.g\.', t)),
        "story": len(re.findall(r'once|story|picture this', t))
    }
    raw = sum(min(5, v) for v in cues.values())
    score = 1 + 4 * (1 - math.exp(-raw/8))
    return round(score,2)

def structure_score(text:str):
    lines = text.splitlines()
    bullets = sum(1 for ln in lines if re.match(r'^\s*[-*•]', ln))
    numbered = sum(1 for ln in lines if re.match(r'^\s*\d+[\).]', ln))
    paragraphs = max(1, len([ln for ln in lines if ln.strip()!='']))
    raw = min(10, bullets + numbered) + min(5, paragraphs//3)
    score = 1 + 4 * (raw / 15)
    return round(score,2)

def simplicity_score(fk_grade: float):
    if fk_grade <= 3: return 3.0
    if fk_grade <= 6: return 4.5
    if fk_grade <= 8: return 5.0
    if fk_grade <= 10: return 4.2
    if fk_grade <= 12: return 3.6
    return 2.8

def latency_to_score(seconds: float, ideal: float, max_t: float):
    """Map latency seconds to a 1–5 score where <=ideal => 5 and >=max_t => 1 (linear in between)."""
    if seconds <= 0:
        return None
    if seconds <= ideal:
        return 5.0
    if seconds >= max_t:
        return 1.0
    frac = (seconds - ideal) / max(1e-9, (max_t - ideal))
    return round(5 - 4*frac, 2)

def build_row(text, expected_keywords):
    metrics = flesch_kincaid(text)
    sim = simplicity_score(metrics["fk_grade"])
    engage = engagement_score(text)
    struct = structure_score(text)
    coverage = keyword_coverage(text, expected_keywords) if expected_keywords else np.nan
    return metrics, sim, engage, struct, coverage

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="LLM Output Evaluator", layout="wide")

st.title("🧪 LLM Output Evaluator — Content Generation (v2)")

st.write(
    "Paste multiple model outputs to a **single generalized prompt**, and score them on readability, simplicity, engagement, structure, keyword coverage, **latency**, and **human quality**."
)

with st.expander("Suggested universal prompt (example)", expanded=False):
    st.code("Explain climate change to a 10-year-old in a clear and engaging way.")

with st.sidebar:
    st.header("Scoring Weights")
    w_readability = st.slider("Weight: Readability (FRE)", 0.0, 1.0, 0.18, 0.02)
    w_simplicity  = st.slider("Weight: Simplicity",        0.0, 1.0, 0.20, 0.02)
    w_engagement  = st.slider("Weight: Engagement",        0.0, 1.0, 0.20, 0.02)
    w_structure   = st.slider("Weight: Structure",         0.0, 1.0, 0.12, 0.02)
    w_coverage    = st.slider("Weight: Keyword coverage",  0.0, 1.0, 0.15, 0.02)
    w_latency     = st.slider("Weight: Latency score",     0.0, 1.0, 0.10, 0.02)
    w_human       = st.slider("Weight: Human quality",     0.0, 1.0, 0.05, 0.02)

    total_w = max(1e-6, w_readability + w_simplicity + w_engagement + w_structure + w_coverage + w_latency + w_human)
    st.caption(f"Total weight: {total_w:.2f} (normalized to 1.0 under the hood)")

    st.markdown("---")
    st.header("Optional Keyword Checklist")
    st.caption("Add key ideas you expect the answer to include (one per line).")
    kw_text = st.text_area("Expected keywords / key ideas", height=120, placeholder="greenhouse gases\nglobal warming\nburning fossil fuels\nreduce emissions\nrenewable energy")
    expected_keywords = [k.strip() for k in kw_text.splitlines() if k.strip()]

    st.markdown("---")
    st.header("Latency Scoring Settings")
    ideal_t = st.number_input("Ideal latency (seconds) → score 5", min_value=0.0, value=3.0, step=0.5)
    max_t   = st.number_input("Max latency (seconds) → score 1",   min_value=0.1, value=15.0, step=0.5)

st.subheader("Paste model outputs + timings + (optional) human quality")
st.caption("Rename models; paste outputs; add time (sec) and optional human score (1–5). Leave unused models blank.")

default_models = ["GPT-5", "Claude", "Gemini", "Grok", "Llama 3"]
cols = st.columns(5)

model_names, model_texts, model_secs, model_human = [], [], [], []

for i, c in enumerate(cols):
    with c:
        name = st.text_input(f"Model {i+1} name", value=default_models[i] if i < len(default_models) else f"Model {i+1}")
        txt = st.text_area(f"{name} output", height=220, placeholder="Paste the model's answer here...")
        sec = st.number_input(f"{name} time (sec)", min_value=0.0, value=0.0, step=0.1)
        hq  = st.number_input(f"{name} human quality (1–5, optional)", min_value=0.0, max_value=5.0, value=0.0, step=0.5)
        model_names.append(name.strip())
        model_texts.append(txt.strip())
        model_secs.append(sec)
        model_human.append(hq)

st.markdown("---")
if st.button("Evaluate"):
    rows = []
    radar = {"labels": [], "simplicity": [], "engagement": [], "structure": [], "coverage": [], "readability": [], "latency": [], "human": []}

    for name, text, secs, human_q in zip(model_names, model_texts, model_secs, model_human):
        if not text:
            continue
        metrics, sim, engage, struct, coverage = build_row(text, expected_keywords)
        fre = metrics["flesch_reading_ease"]
        fre_norm = 1 + 4 * max(0, min(100, fre)) / 100.0
        cov5 = (coverage*5) if not np.isnan(coverage) else None

        lat_score = latency_to_score(secs, ideal_t, max_t) if secs>0 else None

        # Auto quality (heuristic composite, independent of latency/human)
        parts = [fre_norm, sim, engage, struct, cov5 if cov5 is not None else 0]
        weights_auto = np.array([1,1,1,1,1 if cov5 is not None else 0])
        if weights_auto.sum() == 0:
            auto_quality = np.mean([fre_norm, sim, engage, struct])
        else:
            weights_auto = weights_auto / max(1e-9, weights_auto.sum())
            auto_quality = float(np.dot(weights_auto, parts))
        auto_quality = round(auto_quality, 2)

        # Overall with weights (missing optional pieces contribute 0)
        W = w_readability + w_simplicity + w_engagement + w_structure + w_coverage + w_latency + w_human
        W = W if W>0 else 1.0
        overall = (
            (w_readability/W) * fre_norm +
            (w_simplicity/W)  * sim +
            (w_engagement/W)  * engage +
            (w_structure/W)   * struct +
            (w_coverage/W)    * ((cov5) if cov5 is not None else 0) +
            (w_latency/W)     * ((lat_score) if lat_score is not None else 0) +
            (w_human/W)       * (human_q if human_q>0 else 0)
        )

        row = {
            "Model": name,
            "Latency (s)": secs if secs>0 else None,
            "Latency Score (1-5)": lat_score,
            "Flesch Reading Ease": round(fre,2),
            "FK Grade": metrics["fk_grade"],
            "Words / Sentence": metrics["w_per_sent"],
            "Syllables / Word": metrics["syll_per_word"],
            "Simplicity (1-5)": sim,
            "Engagement (1-5)": engage,
            "Structure (1-5)": struct,
            "Keyword Coverage (0-1)": coverage if not np.isnan(coverage) else None,
            "Auto Quality (1-5)": auto_quality,
            "Human Quality (1-5)": (human_q if human_q>0 else None),
            "Overall (1-5)": round(overall,2)
        }
        rows.append(row)

        # Radar data
        radar["labels"].append(name)
        radar["simplicity"].append(sim)
        radar["engagement"].append(engage)
        radar["structure"].append(struct)
        radar["coverage"].append((coverage*5) if not np.isnan(coverage) else 0)
        radar["readability"].append(fre_norm)
        radar["latency"].append(lat_score if lat_score is not None else 0)
        radar["human"].append(human_q if human_q>0 else 0)

    if not rows:
        st.warning("Please paste at least one model output.")
    else:
        df = pd.DataFrame(rows).sort_values("Overall (1-5)", ascending=False).reset_index(drop=True)
        st.success("Evaluation complete.")
        st.dataframe(df, use_container_width=True)

        # Radar plots
        def radar_plot(metric_name, values):
            labels = radar["labels"]
            if not labels:
                return
            N = len(labels)
            angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
            values = values[:]  # copy
            values += values[:1]
            angles += angles[:1]

            fig = plt.figure(figsize=(4.5, 4.5))
            ax = plt.subplot(111, polar=True)
            ax.set_theta_offset(np.pi / 2)
            ax.set_theta_direction(-1)
            plt.xticks(angles[:-1], labels)
            ax.set_rlabel_position(0)
            ax.plot(angles, values)
            ax.fill(angles, values, alpha=0.1)
            ax.set_title(metric_name)
            st.pyplot(fig)

        c1, c2, c3 = st.columns(3)
        with c1: radar_plot("Simplicity (1–5)", radar["simplicity"][:])
        with c2: radar_plot("Engagement (1–5)", radar["engagement"][:])
        with c3: radar_plot("Structure (1–5)", radar["structure"][:])
        c4, c5 = st.columns(2)
        with c4: radar_plot("Keyword Coverage (0–5)", radar["coverage"][:])
        with c5: radar_plot("Readability (0–5)", radar["readability"][:])
        c6, c7 = st.columns(2)
        with c6: radar_plot("Latency Score (1–5)", radar["latency"][:])
        with c7: radar_plot("Human Quality (1–5)", radar["human"][:])

        st.markdown("### Tips")
        st.markdown("- **Enter time (seconds)** for each model to factor in latency.\n"
                    "- Use **Human Quality** for a quick subjective check alongside the **Auto Quality**.\n"
                    "- Adjust **weights** in the sidebar to reflect your priorities.\n"
                    "- Export results via the download section below.")

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download scores as CSV", data=csv, file_name="llm_evaluator_scores_v2.csv", mime="text/csv")

st.markdown("---")
st.caption("v2 — Adds latency (seconds) and human quality inputs. Auto Quality is a composite of heuristics. For factual tasks, add claim/citation checks in v3.")
