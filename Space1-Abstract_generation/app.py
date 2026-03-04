import os
import urllib.parse
import trafilatura
from google import genai 
from google.genai import types
import gradio as gr

# ── Gemini setup ──────────────────────────────────────────────────────


METRICS_SPACE_URL = "https://huggingface.co/spaces/DavidL72Code/abstract-metrics"

# ── Article fetcher ───────────────────────────────────────────────────
def fetch_article(url: str) -> str:
    try:
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(
            downloaded, include_comments=False,
            include_tables=False, no_fallback=False
        )
        return text or ""
    except Exception:
        return ""

# ── Gemini call ───────────────────────────────────────────────────────
def call_gemini(prompt, model="gemini-2.5-flash", temperature=0.7):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            top_p=0.95,
            top_k=40,
            max_output_tokens=8192,
        )
    )
    return {
        "choices": [{"message": {"role": "assistant", "content": response.text},
                     "finish_reason": response.candidates[0].finish_reason.name if response.candidates else None}],
        "usage": {
            "prompt_tokens":     response.usage_metadata.prompt_token_count,
            "completion_tokens": response.usage_metadata.candidates_token_count,
            "total_tokens":      response.usage_metadata.total_token_count
        },
        "model": model
    }

# ── Prompt builder (your exact Colab prompt) ──────────────────────────
def build_prompt(article: str) -> str:
    return f"""**Role Prompting** You are a professional abstract writer who has viewed and written over 100+ abstracts.

**Chain of Thought** Before writing the abstract think through these significant questions:
[1. What is the core problem being solved?, 2. Why does it matter (one sentence)?, 3. What is the key method/contribution?, 4. What are the most important results be specific?, 5. What is the takeaway for the field?]

**Few Shot prompt** Here are two good abstract examples. Study these two abstracts very carefully. Do not write about the contents in them. Mirror their sentence structure, directness, and academic tone exactly. Avoid filler phrases:

[1. Abstract Text: Human cognitive and linguistic generativity depends on the ability to identify abstract relationships between perceptually dissimilar items. Marcus et al. (1999) found that human infants can rapidly discover and generalize patterns of syllable repetition (reduplication) that depend on the abstract property of identity, but simple recurrent neural networks (SRNs) could not. They interpreted these results as evidence that purely associative neural network models provide an inadequate framework for characterizing the fundamental generativity of human cognition. Here, we present a series of deep long short-term memory (LSTM) models that identify abstract syllable repetition patterns and words based on training with cochleagrams that represent auditory stimuli. We demonstrate that models trained to identify individual syllable trigram words and models trained to identify reduplication patterns discover representations that support classification of abstract repetition patterns. Simulations examined the effects of training categories (words vs. patterns) and pretraining to identify syllables, on the development of hidden node representations that support repetition pattern discrimination. Representational similarity analyses (RSA) comparing patterns of regional brain activity based on MRI-constrained MEG/EEG data to patterns of hidden node activation elicited by the same stimuli showed a significant correlation between brain activity localized in primarily posterior temporal regions and representations discovered by the models. These results suggest that associative mechanisms operating over discoverable representations that capture abstract stimulus properties account for a critical example of human cognitive generativity.,

2. Abstract Text: Artificial intelligence holds great promise in terms of beneficial, accurate and effective preventive and curative interventions. At the same time, there is also awareness of potential risks and harm that may be caused by unregulated developments of artificial intelligence. Guiding principles are being developed around the world to foster trustworthy development and application of artificial intelligence systems. These guidelines can support developers and governing authorities when making decisions about the use of artificial intelligence. The High-Level Expert Group on Artificial Intelligence set up by the European Commission launched the report Ethical guidelines for trustworthy artificial intelligence in 2019. The report aims to contribute to reflections and the discussion on the ethics of artificial intelligence technologies also beyond the countries of the European Union (EU). In this paper, we use the global health sector as a case and argue that the EU's guidance leaves too much room for local, contextualized discretion for it to foster trustworthy artificial intelligence globally. We point to the urgency of shared globalized efforts to safeguard against the potential harms of artificial intelligence technologies in health care.]

**Final Prompt Instruction** You are to incorporate all these prompting strategies intertwined together and cohesively to produce a professional grade abstract about this paper: {article}.

Requirements:
- Open the abstract with a strong specific contextualized statement.
- Do not open with a vague definition or broad generalization.
- Don't add any fluff or hallucinate any material, use what is given to you.
- Just output an abstract in paragraphs, not one line."""

# ── Generate + build redirect URL for Space 2 ─────────────────────────
def generate(url_or_text: str, paper_title: str, history: list, temperature: float):
    history   = history or []
    is_url    = url_or_text.strip().startswith("http")
    source_url = url_or_text.strip() if is_url else ""

    if is_url:
        article = fetch_article(url_or_text.strip())
        if not article:
            history.append({"role": "user", "content": url_or_text})
            history.append({"role": "assistant", "content": "⚠️ Could not fetch article. Please paste the text directly."})
            return history, "", "*—*", "", gr.update(visible=False)
    else:
        article = url_or_text.strip()

    prompt   = build_prompt(article)
    result   = call_gemini(prompt, temperature=temperature)
    abstract = result["choices"][0]["message"]["content"]
    tokens   = result["usage"]["total_tokens"]

    history.append({"role": "user", "content": url_or_text})
    history.append({"role": "assistant", "content": abstract})

    # Pass abstract + title + source URL to Space 2 via query params
    params = urllib.parse.urlencode({
        "abstract": abstract.strip(),
        "title":    paper_title.strip() if paper_title else "Untitled",
        "url":      source_url
    })
    redirect = f"{METRICS_SPACE_URL}?{params}"

    link_html = f'<a href="{redirect}" target="_blank" style="display:block;padding:10px;background:#6366f1;color:white;text-align:center;border-radius:8px;text-decoration:none;font-weight:bold;">📊 Open in Metrics Space →</a>'
    return history, abstract, f"*Tokens used: {tokens}*", gr.update(value=link_html, visible=True)

# ── UI ────────────────────────────────────────────────────────────────
with gr.Blocks(theme=gr.themes.Soft(), title="Abstract Generator") as demo:
    gr.Markdown("# 📄 Abstract Generator\nPowered by **Gemini 2.5 Flash** · Generates and auto-sends to Metrics Space.")
    redirect_url  = gr.State("")
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Settings")
            paper_title = gr.Textbox(label="📝 Paper Title", placeholder="e.g. Recursive Language Models")
            temperature = gr.Slider(minimum=0.1, maximum=1.0, value=0.7, step=0.05, label="Temperature")

            gr.Markdown("---")
            gr.Markdown("### 📊 Send to Metrics")
            last_abstract = gr.Textbox(label="Last Generated Abstract", lines=6,
                                        interactive=False, placeholder="Auto-fills after generation...")
            token_display = gr.Markdown("*Token usage appears here*")
            metrics_link_out = gr.HTML(visible=False)
            gr.Markdown("<small>Opens Metrics Space with abstract + title pre-filled and Gemini auto-scores loaded</small>")

        with gr.Column(scale=2):
            gr.Markdown("### 💬 Generator")
            chatbot    = gr.Chatbot(height=480, show_label="")
            user_input = gr.Textbox(
                placeholder="Paste article URL (https://...) or raw article text...",
                label="Input", lines=3
            )
            with gr.Row():
                clear_btn  = gr.Button("🗑️ Clear", variant="stop")
                submit_btn = gr.Button("✨ Generate Abstract", variant="primary")

    all_outputs = [chatbot, last_abstract, token_display, metrics_link_out]

    submit_btn.click(generate, inputs=[user_input, paper_title, chatbot, temperature], outputs=all_outputs)
    user_input.submit(generate, inputs=[user_input, paper_title, chatbot, temperature], outputs=all_outputs)
    clear_btn.click(
        lambda: ([], "", "*Token usage appears here*", "", gr.update(visible=False), ""),
        outputs=[chatbot, last_abstract, token_display, metrics_link_out, user_input]
    )
    

demo.launch()
