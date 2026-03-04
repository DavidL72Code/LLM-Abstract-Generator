import os
import io
import csv
import json
import math
import random
import pandas as pd
import gradio as gr
import plotly.graph_objects as go
from datetime import datetime
from huggingface_hub import HfApi, hf_hub_download
from google import genai
from google.genai import types
import trafilatura

# ── Config ────────────────────────────────────────────────────────────
HF_TOKEN     = os.environ["HF_TOKEN"]
GEMINI_KEY   = os.environ["GEMINI_API_KEY"]
DATASET_REPO = "DavidL72Code/abstract-scores"  # ← change this
CSV_FILE     = "results.csv"
VOTES_FILE   = "votes.csv"

api = HfApi(token=HF_TOKEN)
client=genai.Client(api_key=GEMINI_KEY)

# ── Your exact metrics from Colab ─────────────────────────────────────
METRICS = ["accuracy", "completeness", "clarity", "tone", "groundedness"]
WEIGHTS = {
    "accuracy":     0.30,
    "completeness": 0.25,
    "clarity":      0.20,
    "tone":         0.15,
    "groundedness": 0.10
}

def weighted_score(scores: dict) -> float:
    return round(sum(WEIGHTS[m] * scores[m] for m in METRICS), 4)

def weighted_mae(human: dict, other: dict) -> float:
    return round(sum(WEIGHTS[m] * abs(human[m] - other[m]) for m in METRICS), 4)

def error_reduction(mae_naive: float, mae_chain: float) -> float:
    return 0.0 if mae_naive == 0 else round(1 - mae_chain / mae_naive, 4)

def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    return sum(math.comb(n, i) * (p**i) * ((1-p)**(n-i)) for i in range(k, n+1))

def compute_preference_stats(k: int, n: int):
    p_hat   = round(k / n, 4) if n > 0 else 0
    p_value = round(binom_sf(k, n), 4) if n > 0 else 1.0
    return p_hat, p_value

# ── trafilatura abstract extractor ───────────────────────────────────
def fetch_abstract_from_url(url: str) -> str:
    """
    Best-effort abstract extraction from a paper URL.
    Tries to isolate just the abstract section; falls back to
    first 600 chars of extracted text if no abstract marker found.
    """
    if not url or not url.startswith("http"):
        return ""
    try:
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            no_fallback=False
        ) or ""

        # Try to isolate abstract section by common markers
        lower = text.lower()
        for marker in ["abstract\n", "abstract—", "abstract -", "abstract:"]:
            idx = lower.find(marker)
            if idx != -1:
                # Take text from marker up to ~800 chars or next section
                chunk = text[idx + len(marker):idx + len(marker) + 800].strip()
                # Cut off at next likely section header
                for stopper in ["\nintroduction", "\n1.", "\nkeywords", "\n\n\n"]:
                    stop_idx = chunk.lower().find(stopper)
                    if stop_idx > 100:
                        chunk = chunk[:stop_idx].strip()
                        break
                if len(chunk) > 100:
                    return chunk

        # Fallback — first 600 chars of extracted text
        return text[:600].strip() if text else ""
    except Exception:
        return ""

# ── HF file helpers ───────────────────────────────────────────────────
def _download_csv(filename: str) -> list:
    try:
        path = hf_hub_download(
            repo_id=DATASET_REPO, filename=filename,
            repo_type="dataset", token=HF_TOKEN
        )
        with open(path) as f:
            return list(csv.DictReader(f))
    except Exception:
        return []

def _upload_csv(filename: str, rows: list, fieldnames: list):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    api.upload_file(
        path_or_fileobj=buf.getvalue().encode(),
        path_in_repo=filename,
        repo_id=DATASET_REPO, repo_type="dataset",
        commit_message=f"Update {filename} {datetime.utcnow().isoformat()}"
    )

# ── Gemini auto-scoring ───────────────────────────────────────────────
AUTOSCORE_PROMPT = """You are an expert academic evaluator. Score the following AI-generated abstract against the published human abstract on each of these 5 criteria, scale 0.0–5.0 in increments of 0.5:

- accuracy: Does it correctly represent the paper's claims and findings?
- completeness: Does it cover problem, method, results, and takeaway?
- clarity: Is it clearly and precisely written?
- tone: Is the academic tone appropriate and consistent?
- groundedness: Are all claims grounded in the actual paper content?

AI-generated abstract:
\"\"\"{ai_abstract}\"\"\"

Published human abstract (ground truth):
\"\"\"{human_abstract}\"\"\"

Respond ONLY with valid JSON, no explanation, no markdown:
{{"accuracy": 4.0, "completeness": 3.5, "clarity": 4.5, "tone": 4.0, "groundedness": 4.0}}"""

def auto_score(ai_abstract: str, human_abstract: str):
    if not ai_abstract or not human_abstract:
        return (4.0,)*5 + (4.5,)*5 + ("⚠️ Both abstracts needed to auto-score.",)
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=AUTOSCORE_PROMPT.format(
                ai_abstract=ai_abstract[:2000],
                human_abstract=human_abstract[:2000]
            ),
            config=types.GenerateContentConfig(temperature=0.2)
        )
        text = response.text.strip()
        if "```" in text:
            text = text.split("```")[1].replace("json", "").strip()
        scores  = json.loads(text)
        ai_vals = [float(scores.get(m, 4.0)) for m in METRICS]
        hu_vals = [min(float(scores.get(m, 4.0)) + 0.5, 5.0) for m in METRICS]
        return (*ai_vals, *hu_vals, "✅ Auto-scored! Review sliders before saving.")
    except Exception as e:
        return (4.0,)*5 + (4.5,)*5 + (f"⚠️ Auto-score failed: {e}",)

# ── Results CSV ───────────────────────────────────────────────────────
RESULT_FIELDS = [
    "timestamp", "paper_title", "paper_url",
    "ai_abstract", "human_abstract",
    "ai_accuracy", "ai_completeness", "ai_clarity", "ai_tone", "ai_groundedness",
    "hu_accuracy", "hu_completeness", "hu_clarity", "hu_tone", "hu_groundedness",
    "ai_weighted_score", "hu_weighted_score",
    "wmae_naive", "wmae_chain", "error_reduction_pct",
]

def save_result(row: dict):
    existing = _download_csv(CSV_FILE)
    existing.append(row)
    _upload_csv(CSV_FILE, existing, RESULT_FIELDS)

# ── Votes CSV ─────────────────────────────────────────────────────────
VOTE_FIELDS = ["timestamp", "paper_title", "paper_url", "winner"]

def save_vote(paper_title: str, paper_url: str, winner: str):
    existing = _download_csv(VOTES_FILE)
    existing.append({
        "timestamp":   datetime.utcnow().isoformat(),
        "paper_title": paper_title,
        "paper_url":   paper_url or "",
        "winner":      winner   # "AI" or "Human"
    })
    _upload_csv(VOTES_FILE, existing, VOTE_FIELDS)

# ── Analyze ───────────────────────────────────────────────────────────
def analyze(
    paper_title, paper_url, ai_abstract, human_abstract,
    ai_acc, ai_comp, ai_clar, ai_tone, ai_grnd,
    hu_acc, hu_comp, hu_clar, hu_tone, hu_grnd,
):
    if not ai_abstract or not human_abstract:
        return None, None, None, "⚠️ Both abstracts are required."

    ai_scores = dict(zip(METRICS, [ai_acc, ai_comp, ai_clar, ai_tone, ai_grnd]))
    hu_scores = dict(zip(METRICS, [hu_acc, hu_comp, hu_clar, hu_tone, hu_grnd]))
    ws_ai = weighted_score(ai_scores)
    ws_hu = weighted_score(hu_scores)
    naive = {"accuracy":1.5,"completeness":2,"clarity":3,"tone":4,"groundedness":1.5}
    mae_n = weighted_mae(hu_scores, naive)
    mae_c = weighted_mae(hu_scores, ai_scores)
    err_r = error_reduction(mae_n, mae_c)

    labels  = [m.title() for m in METRICS]
    ai_vals = [ai_scores[m] for m in METRICS]
    hu_vals = [hu_scores[m] for m in METRICS]

    bar_fig = go.Figure(data=[
        go.Bar(name="🤖 AI Generated",   x=labels, y=ai_vals, marker_color="#6366f1"),
        go.Bar(name="👤 Human Baseline", x=labels, y=hu_vals, marker_color="#10b981")
    ])
    bar_fig.update_layout(
        barmode="group", title="Rubric Score Comparison",
        yaxis=dict(range=[0, 5.5], title="Score (0–5)"),
        template="plotly_white", legend=dict(orientation="h", y=1.12)
    )

    radar_fig = go.Figure(data=[
        go.Scatterpolar(r=ai_vals+[ai_vals[0]], theta=labels+[labels[0]],
                        fill='toself', name="🤖 AI", line_color="#6366f1"),
        go.Scatterpolar(r=hu_vals+[hu_vals[0]], theta=labels+[labels[0]],
                        fill='toself', name="👤 Human", line_color="#10b981")
    ])
    radar_fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,5])),
        title="Radar Profile", template="plotly_white"
    )

    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=ws_ai,
        delta={"reference": ws_hu, "valueformat": ".3f"},
        title={"text": "🤖 AI Weighted Score vs 👤 Human"},
        gauge={
            "axis": {"range": [0,5]}, "bar": {"color": "#6366f1"},
            "steps": [{"range":[0,ws_hu],"color":"#d1fae5"},
                      {"range":[ws_hu,5],"color":"#ede9fe"}],
            "threshold": {"line":{"color":"#10b981","width":4},
                          "thickness":0.75,"value":ws_hu}
        }
    ))
    gauge_fig.update_layout(template="plotly_white", height=300)

    summary = f"""### 📊 Results — *{paper_title or 'Untitled'}*
| Metric | AI | Human | Δ Weighted |
|--------|----|----|---|
""" + "\n".join(
        f"| {m.title()} | {ai_scores[m]} | {hu_scores[m]} | {round(WEIGHTS[m]*(ai_scores[m]-hu_scores[m]),3):+} |"
        for m in METRICS
    ) + f"""
---
**🤖 AI Weighted Score:** `{ws_ai:.3f} / 5.0`  
**👤 Human Weighted Score:** `{ws_hu:.3f} / 5.0`  
**Weighted MAE (AI vs Human):** `{mae_c:.3f}`  
**Error Reduction vs Naive:** `{err_r*100:.1f}%`
"""
    return bar_fig, radar_fig, gauge_fig, summary

def save_rubric(
    paper_title, paper_url, ai_abstract, human_abstract,
    ai_acc, ai_comp, ai_clar, ai_tone, ai_grnd,
    hu_acc, hu_comp, hu_clar, hu_tone, hu_grnd,
):
    ai_scores = dict(zip(METRICS, [ai_acc, ai_comp, ai_clar, ai_tone, ai_grnd]))
    hu_scores = dict(zip(METRICS, [hu_acc, hu_comp, hu_clar, hu_tone, hu_grnd]))
    ws_ai = weighted_score(ai_scores)
    ws_hu = weighted_score(hu_scores)
    naive = {"accuracy":1.5,"completeness":2,"clarity":3,"tone":4,"groundedness":1.5}
    mae_n = weighted_mae(hu_scores, naive)
    mae_c = weighted_mae(hu_scores, ai_scores)
    err_r = error_reduction(mae_n, mae_c)
    try:
        save_result({
            "timestamp":    datetime.utcnow().isoformat(),
            "paper_title":  paper_title or "Untitled",
            "paper_url":    paper_url or "",
            "ai_abstract":  ai_abstract[:400],
            "human_abstract": human_abstract[:400],
            **{f"ai_{m}": ai_scores[m] for m in METRICS},
            **{f"hu_{m}": hu_scores[m] for m in METRICS},
            "ai_weighted_score": ws_ai,
            "hu_weighted_score": ws_hu,
            "wmae_naive":   mae_n,
            "wmae_chain":   mae_c,
            "error_reduction_pct": round(err_r*100, 2),
        })
        return f"✅ Saved! AI={ws_ai:.3f} | Human={ws_hu:.3f}"
    except Exception as e:
        return f"❌ Save failed: {e}"

# ── A/B voting helpers ────────────────────────────────────────────────
def prepare_vote(ai_abstract: str, human_abstract: str, paper_title: str, paper_url: str):
    """Randomly assign AI/Human to positions A/B for blind voting."""
    if not ai_abstract or not human_abstract:
        return "", "", {}, "⚠️ Both abstracts must be loaded before voting."

    if random.random() > 0.5:
        text_a, text_b = ai_abstract, human_abstract
        pos_map = {"A": "AI", "B": "Human"}
    else:
        text_a, text_b = human_abstract, ai_abstract
        pos_map = {"A": "Human", "B": "AI"}

    votes    = _download_csv(VOTES_FILE)
    n_votes  = sum(1 for v in votes if v.get("paper_title") == paper_title)
    status   = f"*{n_votes} vote{'s' if n_votes != 1 else ''} recorded for this paper. Abstracts shuffled — no labels shown until after vote.*"

    return text_a, text_b, pos_map, status

def cast_vote(clicked: str, paper_title: str, paper_url: str, pos_map: dict):
    if not pos_map:
        return "⚠️ Load abstracts first.", gr.update(interactive=True), gr.update(interactive=True)
    winner = pos_map.get(clicked, clicked)
    try:
        save_vote(paper_title, paper_url, winner)
        reveal = (f"✅ Vote recorded! **Abstract {clicked}** was the **{winner}** abstract.\n\n"
                  f"Position A = {pos_map['A']} · Position B = {pos_map['B']}")
        return reveal, gr.update(interactive=False), gr.update(interactive=False)
    except Exception as e:
        return f"❌ Vote failed: {e}", gr.update(interactive=True), gr.update(interactive=True)

# ── History ───────────────────────────────────────────────────────────
def load_history():
    results = _download_csv(CSV_FILE)
    votes   = _download_csv(VOTES_FILE)

    if not results and not votes:
        return None, None, "No saved results yet."

    agg_md = ""

    # ── Rubric scores ─────────────────────────────────────────────────
    if results:
        df = pd.DataFrame(results)
        for col in ["ai_weighted_score", "hu_weighted_score",
                    "wmae_chain", "error_reduction_pct"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Overall averages
        avg_ai   = df["ai_weighted_score"].mean()
        avg_hu   = df["hu_weighted_score"].mean()
        avg_wmae = df["wmae_chain"].mean()
        avg_err  = df["error_reduction_pct"].mean()

        # Bar chart — just 2 bars: avg AI vs avg Human weighted score
        score_fig = go.Figure(data=[
            go.Bar(name="🤖 AI",    x=["Avg Weighted Score"], y=[avg_ai],  marker_color="#6366f1"),
            go.Bar(name="👤 Human", x=["Avg Weighted Score"], y=[avg_hu], marker_color="#10b981")
        ])
        score_fig.update_layout(
            barmode="group",
            title="Average Weighted Score: AI vs Human (All Papers)",
            yaxis=dict(range=[0, 5.5], title="Score (0–5)"),
            template="plotly_white",
            legend=dict(orientation="h", y=1.12)
        )

        agg_md += f"""### 📊 Overall Rubric Results ({len(df)} evaluations)
| Metric | Value |
|--------|-------|
| **Avg AI Weighted Score** | `{avg_ai:.3f} / 5.0` |
| **Avg Human Weighted Score** | `{avg_hu:.3f} / 5.0` |
| **Avg WMAE (AI vs Human)** | `{avg_wmae:.3f}` |
| **Avg Error Reduction vs Naive** | `{avg_err:.1f}%` |

---
### 📋 Per-Paper Breakdown
| Paper | AI Score | Human Score | WMAE | Error Reduction |
|-------|----------|-------------|------|-----------------|
"""
        for _, row in df.iterrows():
            agg_md += f"| {row['paper_title']} | {float(row['ai_weighted_score']):.3f} | {float(row['hu_weighted_score']):.3f} | {float(row['wmae_chain']):.3f} | {float(row['error_reduction_pct']):.1f}% |\n"

    else:
        score_fig = None

    # ── A/B votes — all aggregated together ──────────────────────────
    if votes:
        vdf = pd.DataFrame(votes)
        n     = len(vdf)
        k     = (vdf["winner"] == "AI").sum()
        p_hat, p_val = compute_preference_stats(int(k), int(n))

        # Single gauge showing overall preference rate
        pref_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(p_hat * 100, 1),
            title={"text": f"🗳️ Overall AI Preference Rate (n={n})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#6366f1"},
                "steps": [
                    {"range": [0, 50],  "color": "#d1fae5"},
                    {"range": [50, 100],"color": "#ede9fe"}
                ],
                "threshold": {
                    "line": {"color": "gray", "width": 4},
                    "thickness": 0.75, "value": 50
                }
            }
        ))
        pref_fig.update_layout(template="plotly_white", height=300)

        sig = "✅ Significant (p<0.05)" if p_val < 0.05 else "— Not significant yet"
        agg_md += f"""
---
### 🗳️ Overall A/B Preference (All Papers Combined)
| Metric | Value |
|--------|-------|
| **Total Votes** | `{n}` |
| **AI Preferred** | `{k} ({p_hat*100:.1f}%)` |
| **Human Preferred** | `{n-k} ({(1-p_hat)*100:.1f}%)` |
| **Binomial p-value** | `{p_val:.4f}` — {sig} |

---
### 📋 Per-Paper Vote Breakdown
| Paper | Votes | AI Wins | Pref Rate |
|-------|-------|---------|-----------|
"""
        for title, grp in vdf.groupby("paper_title"):
            n_p   = len(grp)
            k_p   = (grp["winner"] == "AI").sum()
            ph, _ = compute_preference_stats(int(k_p), int(n_p))
            agg_md += f"| {title} | {n_p} | {k_p} | {ph*100:.1f}% |\n"

    else:
        pref_fig = None

    if not agg_md:
        agg_md = "No results yet."

    return score_fig, pref_fig, agg_md
            
# ── UI ────────────────────────────────────────────────────────────────
with gr.Blocks(theme=gr.themes.Soft(), title="Abstract Metrics") as demo:
    gr.Markdown("# 📊 Abstract Metrics & Visualization")

    # Shared state across tabs
    shared_ai_abstract    = gr.State("")
    shared_human_abstract = gr.State("")
    shared_title          = gr.State("")
    shared_url            = gr.State("")

    with gr.Tabs():

        # ── Tab 1: Evaluate ─────────────────────────────────────────
        with gr.Tab("⚡ Evaluate"):

            with gr.Row():
                paper_title_in = gr.Textbox(label="📝 Paper Title",
                                             placeholder="Auto-filled from Generator Space")
                paper_url_in   = gr.Textbox(label="🔗 Paper URL",
                                             placeholder="Auto-filled from Generator Space")

            fetch_status = gr.Markdown()
            fetch_btn    = gr.Button("🔍 Fetch Human Abstract from URL", variant="secondary")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 🤖 AI Abstract")
                    ai_input = gr.Textbox(lines=8, interactive=False,
                                           placeholder="Auto-filled from Generator Space...")
                with gr.Column():
                    gr.Markdown("### 👤 Published Abstract (fetched from URL)")
                    human_input = gr.Textbox(lines=8, interactive=True,
                                              placeholder="Auto-fetched from paper URL — edit if needed...")

            def fetch_human(url: str):
                if not url or not url.startswith("http"):
                    return "", "⚠️ No valid URL provided."
                abstract = fetch_abstract_from_url(url)
                if abstract:
                    return abstract, f"✅ Fetched from `{url}`"
                return "", "⚠️ Could not extract abstract — paste it manually above."

            fetch_btn.click(fetch_human, inputs=[paper_url_in],
                            outputs=[human_input, fetch_status])

            gr.Markdown("---")
            autoscore_btn    = gr.Button("⚡ Auto-Score with Gemini", variant="secondary")
            autoscore_status = gr.Markdown()

            gr.Markdown("### 🎯 Rubric Scores — Review & Adjust")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**🤖 AI Scores**")
                    ai_acc  = gr.Slider(0, 5, value=4.0, step=0.5, label="Accuracy")
                    ai_comp = gr.Slider(0, 5, value=4.0, step=0.5, label="Completeness")
                    ai_clar = gr.Slider(0, 5, value=4.0, step=0.5, label="Clarity")
                    ai_tone = gr.Slider(0, 5, value=4.0, step=0.5, label="Tone")
                    ai_grnd = gr.Slider(0, 5, value=4.0, step=0.5, label="Groundedness")
                with gr.Column():
                    gr.Markdown("**👤 Human Scores**")
                    hu_acc  = gr.Slider(0, 5, value=4.5, step=0.5, label="Accuracy")
                    hu_comp = gr.Slider(0, 5, value=4.5, step=0.5, label="Completeness")
                    hu_clar = gr.Slider(0, 5, value=4.5, step=0.5, label="Clarity")
                    hu_tone = gr.Slider(0, 5, value=4.0, step=0.5, label="Tone")
                    hu_grnd = gr.Slider(0, 5, value=5.0, step=0.5, label="Groundedness")

            autoscore_btn.click(
                auto_score, inputs=[ai_input, human_input],
                outputs=[ai_acc, ai_comp, ai_clar, ai_tone, ai_grnd,
                         hu_acc, hu_comp, hu_clar, hu_tone, hu_grnd,
                         autoscore_status]
            )

            with gr.Row():
                analyze_btn = gr.Button("⚡ Analyze", variant="primary", size="lg")
                save_btn    = gr.Button("💾 Save Rubric Scores", variant="secondary", size="lg")
            save_status = gr.Markdown()

            with gr.Row():
                bar_chart   = gr.Plot()
                radar_chart = gr.Plot()
            gauge_chart = gr.Plot()
            summary_md  = gr.Markdown()

            rubric_inputs = [
                paper_title_in, paper_url_in, ai_input, human_input,
                ai_acc, ai_comp, ai_clar, ai_tone, ai_grnd,
                hu_acc, hu_comp, hu_clar, hu_tone, hu_grnd,
            ]
            analyze_btn.click(analyze, inputs=rubric_inputs,
                outputs=[bar_chart, radar_chart, gauge_chart, summary_md])
            save_btn.click(save_rubric, inputs=rubric_inputs, outputs=[save_status])

            # Push to shared state so A/B Vote tab can read it
            def sync_state(title, url, ai, human):
                return title, url, ai, human

            for trigger in [ai_input, human_input, paper_title_in, paper_url_in]:
                trigger.change(
                    sync_state,
                    inputs=[paper_title_in, paper_url_in, ai_input, human_input],
                    outputs=[shared_title, shared_url, shared_ai_abstract, shared_human_abstract]
                )

        # ── Tab 2: A/B Vote ─────────────────────────────────────────
        with gr.Tab("🗳️ A/B Vote"):
            gr.Markdown("""
            ### Blind Preference Test
            Abstracts are shown in **random order with no labels**. Read both and vote for whichever you think is better written.
            The reveal happens **after** you vote.
            """)

            pos_map_state = gr.State({})
            load_vote_btn = gr.Button("🔀 Shuffle & Load for Voting", variant="secondary")
            vote_status   = gr.Markdown()

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Abstract A")
                    abstract_a = gr.Textbox(lines=12, interactive=False, show_label=False)
                    vote_a_btn = gr.Button("👍 I prefer Abstract A", variant="primary")
                with gr.Column():
                    gr.Markdown("### Abstract B")
                    abstract_b = gr.Textbox(lines=12, interactive=False, show_label=False)
                    vote_b_btn = gr.Button("👍 I prefer Abstract B", variant="primary")

            vote_result = gr.Markdown()

            load_vote_btn.click(
                prepare_vote,
                inputs=[shared_ai_abstract, shared_human_abstract,
                        shared_title, shared_url],
                outputs=[abstract_a, abstract_b, pos_map_state, vote_status]
            )
            vote_a_btn.click(
                lambda pm, t, u: cast_vote("A", t, u, pm),
                inputs=[pos_map_state, shared_title, shared_url],
                outputs=[vote_result, vote_a_btn, vote_b_btn]
            )
            vote_b_btn.click(
                lambda pm, t, u: cast_vote("B", t, u, pm),
                inputs=[pos_map_state, shared_title, shared_url],
                outputs=[vote_result, vote_a_btn, vote_b_btn]
            )

        # ── Tab 3: History & Trends ─────────────────────────────────
        with gr.Tab("📈 History & Trends"):
            gr.Markdown("Aggregate results across all papers.")
            refresh_btn = gr.Button("🔄 Load All Results", variant="primary")
            score_chart = gr.Plot(label="Avg Weighted Score")
            pref_chart  = gr.Plot(label="Overall A/B Preference")
            history_md  = gr.Markdown()
            refresh_btn.click(load_history, outputs=[score_chart, pref_chart, history_md])

    # ── Auto-fill from Space 1 URL params + auto-fetch human abstract ─
    def load_from_params(request: gr.Request):
        params = dict(request.query_params)
        abstract = params.get("abstract", "")
        title    = params.get("title", "")
        url      = params.get("url", "")
    
        fetch_status_msg = ""
        human_abstract   = ""
    
        if url:
            human_abstract = fetch_abstract_from_url(url)
            fetch_status_msg = f"✅ Fetched from `{url}`" if human_abstract else "⚠️ Could not extract abstract — paste manually."
    
        return abstract, title, url, human_abstract, fetch_status_msg

    demo.load(
        load_from_params,
        inputs=None,
        outputs=[ai_input, paper_title_in, paper_url_in, human_input, fetch_status]
    )


demo.launch()
