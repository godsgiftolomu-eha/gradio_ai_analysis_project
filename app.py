"""
app.py — Product Analytics & AI Assistant  (Gradio frontend)
=============================================================
Three standalone pages assembled into a TabbedInterface:

  Page 1 — EDA Analysis
  Page 2 — Machine Learning
  Page 3 — AI Product Assistant

Cloud-deployment design
-----------------------
All heavy work (data loading, figure generation, ML training, FAISS index
construction) runs inside a daemon thread that starts immediately when the
process boots.  The Gradio server itself is launched right away so cloud
platforms (Render, Railway, HF Spaces) can detect the open port within their
startup-timeout window (~60 s).

Each page uses a `page.load()` event that blocks on `_ready.wait()` — the
browser will show a "Loading..." banner until background init completes, then
all charts/tables/dropdowns are pushed to the client automatically.
"""

import os
import uuid
import threading
import warnings

warnings.filterwarnings("ignore")

import gradio as gr
import pandas as pd

# ─── Project modules ────────────────────────────────────────────────────────
from config import RAW_CSV_PATH, RAG_CSV_PATH, APP_TITLE, APP_DESCRIPTION, GROQ_MODEL
from eda_analysis import (
    load_data, get_summary_stats, create_rag_subset,
    plot_price_distribution, plot_stock_distribution,
    plot_price_range_distribution, plot_category_analysis,
    plot_availability_breakdown, plot_price_by_category,
    plot_price_vs_availability, plot_top_brands, plot_top_colors,
    plot_size_distribution, plot_correlation_heatmap,
    plot_price_stock_scatter, plot_avg_price_per_availability,
    plot_category_availability_heatmap,
)
from ml_pipeline import run_full_pipeline, predict_availability, predict_price
from rag_agent import initialize_rag, chat_with_agent


# ═════════════════════════════════════════════════════════════════════════════
# BACKGROUND INITIALIZATION
# All expensive startup work runs here, off the main thread, so the Gradio
# server can bind its port immediately.
# ═════════════════════════════════════════════════════════════════════════════

_ready: threading.Event = threading.Event()   # set() when init is complete
_store: dict = {}                             # populated once; read-only after


def _background_init() -> None:
    """
    Load the dataset, generate EDA figures, train ML models, and build
    the RAG vector store — all in one background thread.

    Sets `_ready` when done (or on error) so the UI never deadlocks.
    """
    try:
        print("\n" + "=" * 60)
        print(f"  {APP_TITLE}  — background initialisation")
        print("=" * 60)

        # ── 1. Load & prepare data ────────────────────────────────────────
        print("\n[INIT] Loading dataset ...")
        df         = load_data(RAW_CSV_PATH)
        summary_df = get_summary_stats(df)
        df_rag     = create_rag_subset(df, RAG_CSV_PATH)

        # ── 2. EDA figures ────────────────────────────────────────────────
        print("[INIT] Generating EDA figures ...")
        figs = {
            "price_dist":     plot_price_distribution(df),
            "stock_dist":     plot_stock_distribution(df),
            "price_range":    plot_price_range_distribution(df),
            "category":       plot_category_analysis(df),
            "availability":   plot_availability_breakdown(df),
            "price_by_cat":   plot_price_by_category(df),
            "price_vs_avail": plot_price_vs_availability(df),
            "top_brands":     plot_top_brands(df, n=20),
            "top_colors":     plot_top_colors(df, n=20),
            "size_dist":      plot_size_distribution(df),
            "corr_heatmap":   plot_correlation_heatmap(df),
            "price_stock":    plot_price_stock_scatter(df),
            "avg_per_avail":  plot_avg_price_per_availability(df),
            "cat_avail_heat": plot_category_availability_heatmap(df),
        }
        print("[INIT] EDA figures ready.")

        # ── 3. ML pipeline ────────────────────────────────────────────────
        print("\n[INIT] Training ML models (may take ~30 s) ...")
        ml = run_full_pipeline(df)
        print("[INIT] ML models ready.")

        # ── 4. RAG agent ──────────────────────────────────────────────────
        print("\n[INIT] Building RAG knowledge base + agent ...")
        agent_app, _ = initialize_rag(RAG_CSV_PATH)
        print("[INIT] RAG agent ready.")

        # ── 5. Store everything for the UI handlers ───────────────────────
        _store.update({
            "df":         df,
            "summary_df": summary_df,
            "df_rag":     df_rag,
            "figs":       figs,
            "ml":         ml,
            "agent_app":  agent_app,
            # Dropdown option lists (sorted for readability)
            "categories": sorted(df["Category"].unique().tolist()),
            "brands":     sorted(df["Brand"].unique().tolist()),
            "colors":     sorted(df["Color"].unique().tolist()),
            "sizes":      sorted(df["Size"].unique().tolist()),
            "avail_opts": sorted(df["Availability"].unique().tolist()),
        })

        print("\n[INIT] All components ready — serving requests.\n")

    except Exception as exc:
        # Store the error so the UI can surface it
        _store["init_error"] = str(exc)
        print(f"\n[INIT] ERROR: {exc}\n")
        raise

    finally:
        # Always unblock waiting threads — even if something went wrong
        _ready.set()


# Start immediately so init runs concurrently with UI construction
threading.Thread(target=_background_init, daemon=True, name="app-init").start()


# ─── Helper used by every page.load() handler ─────────────────────────────
def _await_ready() -> None:
    """Block the Gradio event-handler thread until background init completes."""
    _ready.wait()
    if "init_error" in _store:
        raise RuntimeError(f"Initialisation failed: {_store['init_error']}")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — EDA ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), title="EDA Analysis") as eda_page:

    gr.Markdown(f"# Exploratory Data Analysis\n{APP_DESCRIPTION}")

    # Loading banner — hidden once init is complete
    _eda_banner = gr.Markdown(
        "⏳ **Loading data and generating charts — please wait...**",
        visible=True,
    )

    with gr.Tabs():

        # ── Overview ─────────────────────────────────────────────────────
        with gr.Tab("Data Overview"):
            _ov_stats  = gr.Markdown("", visible=False)
            _ov_hdr1   = gr.Markdown("#### Column Summary", visible=False)
            _ov_summ   = gr.Dataframe(label="Column statistics", wrap=True, visible=False)
            _ov_hdr2   = gr.Markdown("#### Sample Records (first 20)", visible=False)
            _ov_sample = gr.Dataframe(label="Raw data preview", wrap=True, visible=False)

        # ── Price & Stock ─────────────────────────────────────────────────
        with gr.Tab("Price & Stock"):
            gr.Markdown("### Price & Stock Distribution Analysis")
            with gr.Row():
                _p_price_dist  = gr.Plot(label="Price Distribution")
            with gr.Row():
                _p_stock_dist  = gr.Plot(label="Stock Distribution")
            with gr.Row():
                _p_price_range = gr.Plot(label="Price Tier Breakdown")
                _p_price_stock = gr.Plot(label="Price vs. Stock Scatter")

        # ── Availability ─────────────────────────────────────────────────
        with gr.Tab("Availability"):
            gr.Markdown("### Product Availability Analysis")
            with gr.Row():
                _p_availability   = gr.Plot(label="Availability Breakdown")
            with gr.Row():
                _p_price_vs_avail = gr.Plot(label="Price by Availability")
                _p_avg_per_avail  = gr.Plot(label="Avg Price & Stock by Availability")

        # ── Categories ───────────────────────────────────────────────────
        with gr.Tab("Categories"):
            gr.Markdown("### Category-Level Analysis")
            with gr.Row():
                _p_category       = gr.Plot(label="Products per Category")
            with gr.Row():
                _p_price_by_cat   = gr.Plot(label="Price Distribution by Category")
            with gr.Row():
                _p_cat_avail_heat = gr.Plot(label="Category × Availability Heatmap")

        # ── Brands & Attributes ───────────────────────────────────────────
        with gr.Tab("Brands & Attributes"):
            gr.Markdown("### Brand, Colour & Size Analysis")
            with gr.Row():
                _p_top_brands   = gr.Plot(label="Top 20 Brands")
                _p_top_colors   = gr.Plot(label="Top 20 Colours")
            with gr.Row():
                _p_size_dist    = gr.Plot(label="Size Distribution")
                _p_corr_heatmap = gr.Plot(label="Feature Correlation Heatmap")

    # ── Load handler: called when a browser tab first opens this page ────
    def _load_eda():
        """Wait for background init, then return all EDA component values."""
        _await_ready()
        df = _store["df"]
        f  = _store["figs"]

        return (
            # Hide the loading banner
            gr.Markdown(visible=False),
            # Overview stats
            gr.Markdown(
                f"**Rows:** {len(df):,}  |  **Columns:** {df.shape[1]}  |  "
                f"**Missing values:** {df.isnull().sum().sum()}  |  "
                f"**Categories:** {df['Category'].nunique()}  |  "
                f"**Brands:** {df['Brand'].nunique()}",
                visible=True,
            ),
            gr.Markdown(visible=True),                            # col header
            gr.Dataframe(value=_store["summary_df"], visible=True),
            gr.Markdown(visible=True),                            # sample header
            gr.Dataframe(value=df.head(20), visible=True),
            # Price & Stock plots
            f["price_dist"],
            f["stock_dist"],
            f["price_range"],
            f["price_stock"],
            # Availability plots
            f["availability"],
            f["price_vs_avail"],
            f["avg_per_avail"],
            # Category plots
            f["category"],
            f["price_by_cat"],
            f["cat_avail_heat"],
            # Brand & Attribute plots
            f["top_brands"],
            f["top_colors"],
            f["size_dist"],
            f["corr_heatmap"],
        )

    eda_page.load(
        fn=_load_eda,
        outputs=[
            _eda_banner,
            _ov_stats, _ov_hdr1, _ov_summ, _ov_hdr2, _ov_sample,
            _p_price_dist, _p_stock_dist, _p_price_range, _p_price_stock,
            _p_availability, _p_price_vs_avail, _p_avg_per_avail,
            _p_category, _p_price_by_cat, _p_cat_avail_heat,
            _p_top_brands, _p_top_colors, _p_size_dist, _p_corr_heatmap,
        ],
    )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MACHINE LEARNING
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), title="Machine Learning") as ml_page:

    gr.Markdown(
        "# Machine Learning Analysis\n"
        "Two supervised learning tasks on the product dataset:\n"
        "- **Classification** — predict Availability status (6 classes)\n"
        "- **Regression** — predict Price in USD\n"
        "\nFeature engineering: frequency-encoded Brand & Color, "
        "label-encoded Size, one-hot-encoded Category."
    )

    _ml_banner = gr.Markdown(
        "**Training ML models — please wait...**",
        visible=True,
    )

    with gr.Tabs():

        # ── Classification ────────────────────────────────────────────────
        with gr.Tab("Availability Classification"):
            _clf_hdr    = gr.Markdown("### Predicting Availability Status", visible=False)
            _clf_table  = gr.Dataframe(label="Classification metrics (test set)", visible=False)
            with gr.Row():
                _p_clf_cmp  = gr.Plot(label="Model Comparison")
            _clf_fi_hdr = gr.Markdown("#### Feature Importances", visible=False)
            with gr.Row():
                _p_clf_feat = gr.Plot(label="Feature Importance")
            _clf_cm_hdr = gr.Markdown("#### Confusion Matrix", visible=False)
            with gr.Row():
                _p_clf_cm   = gr.Plot(label="Confusion Matrix")

        # ── Regression ────────────────────────────────────────────────────
        with gr.Tab("Price Regression"):
            _reg_hdr    = gr.Markdown("### Predicting Product Price (USD)", visible=False)
            _reg_table  = gr.Dataframe(label="Regression metrics (test set)", visible=False)
            with gr.Row():
                _p_reg_cmp  = gr.Plot(label="Model Comparison")
            _reg_fi_hdr = gr.Markdown("#### Feature Importances", visible=False)
            with gr.Row():
                _p_reg_feat = gr.Plot(label="Feature Importance")
            _reg_avp_hdr = gr.Markdown("#### Actual vs. Predicted", visible=False)
            with gr.Row():
                _p_reg_avp  = gr.Plot(label="Actual vs. Predicted")

        # ── Live Prediction ───────────────────────────────────────────────
        with gr.Tab("Live Prediction"):
            gr.Markdown(
                "### Live Prediction Form\n"
                "Fill in the product attributes below and click **Predict** "
                "to get an instant Availability prediction and an estimated Price."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("#### Product Attributes")
                    inp_category      = gr.Dropdown(choices=[], label="Category")
                    inp_brand         = gr.Dropdown(choices=[], label="Brand")
                    inp_color         = gr.Dropdown(choices=[], label="Colour")
                    inp_size          = gr.Dropdown(choices=[], label="Size")
                    inp_price         = gr.Slider(minimum=1, maximum=999, step=1, value=300,
                                                  label="Price (USD)  ← used for availability prediction")
                    inp_stock         = gr.Slider(minimum=1, maximum=999, step=1, value=200,
                                                  label="Stock (units)")
                    inp_avail_for_reg = gr.Dropdown(choices=[], label="Availability  ← used for price prediction")
                    predict_btn       = gr.Button("🔮 Predict", variant="primary", size="lg")

                with gr.Column(scale=1):
                    gr.Markdown("#### Predictions")
                    out_avail_label = gr.Textbox(label="Predicted Availability", interactive=False)
                    out_price_pred  = gr.Textbox(label="Predicted Price (USD)", interactive=False)
                    gr.Markdown("#### Availability Probabilities")
                    out_proba_df    = gr.Dataframe(label="Class probabilities", wrap=True, interactive=False)

    # ── Load handler ──────────────────────────────────────────────────────
    def _load_ml():
        """Wait for init, then populate all ML page components."""
        _await_ready()
        ml = _store["ml"]
        d  = _store

        clf_df = pd.DataFrame([{"Model": m, **v} for m, v in ml["clf_results"].items()])
        reg_df = pd.DataFrame([{"Model": m, **v} for m, v in ml["reg_results"].items()])

        return (
            # Hide loading banner
            gr.Markdown(visible=False),
            # Classification section
            gr.Markdown(f"### Predicting Availability Status  _(best model: **{ml['clf_name']}**)_", visible=True),
            gr.Dataframe(value=clf_df, visible=True),
            ml["figures"]["clf_comparison"],
            gr.Markdown(f"#### {ml['clf_name']} — Feature Importances", visible=True),
            ml["figures"]["clf_feat_importance"],
            gr.Markdown(f"#### {ml['clf_name']} — Confusion Matrix", visible=True),
            ml["figures"]["clf_confusion_matrix"],
            # Regression section
            gr.Markdown(f"### Predicting Product Price (USD)  _(best model: **{ml['reg_name']}**)_", visible=True),
            gr.Dataframe(value=reg_df, visible=True),
            ml["figures"]["reg_comparison"],
            gr.Markdown(f"#### {ml['reg_name']} — Feature Importances", visible=True),
            ml["figures"]["reg_feat_importance"],
            gr.Markdown(f"#### {ml['reg_name']} — Actual vs. Predicted", visible=True),
            ml["figures"]["reg_actual_vs_pred"],
            # Populate live-prediction dropdowns
            gr.Dropdown(choices=d["categories"], value=d["categories"][0]),
            gr.Dropdown(choices=d["brands"],     value=d["brands"][0]),
            gr.Dropdown(choices=d["colors"],     value=d["colors"][0]),
            gr.Dropdown(choices=d["sizes"],      value=d["sizes"][0]),
            gr.Dropdown(choices=d["avail_opts"], value="in_stock"),
        )

    ml_page.load(
        fn=_load_ml,
        outputs=[
            _ml_banner,
            _clf_hdr, _clf_table, _p_clf_cmp, _clf_fi_hdr, _p_clf_feat, _clf_cm_hdr, _p_clf_cm,
            _reg_hdr, _reg_table, _p_reg_cmp, _reg_fi_hdr, _p_reg_feat, _reg_avp_hdr, _p_reg_avp,
            inp_category, inp_brand, inp_color, inp_size, inp_avail_for_reg,
        ],
    )

    # ── Live prediction callback ──────────────────────────────────────────
    def on_predict(category, brand, color, size, price, stock, avail_for_reg):
        """Run both models on the user's inputs and format results."""
        _await_ready()
        ml = _store["ml"]

        pred_label, proba_map = predict_availability(
            category=category,
            price=float(price),
            stock=int(stock),
            brand=brand,
            color=color,
            size=size,
            ml_artifacts=ml,
        )
        pred_price = predict_price(
            category=category,
            stock=int(stock),
            brand=brand,
            color=color,
            size=size,
            availability=avail_for_reg,
            ml_artifacts=ml,
        )
        proba_df = (
            pd.DataFrame(list(proba_map.items()), columns=["Availability Status", "Probability"])
            .sort_values("Probability", ascending=False)
            .reset_index(drop=True)
        )
        proba_df["Probability"] = proba_df["Probability"].map("{:.2%}".format)
        return pred_label, f"${pred_price:.2f} USD", proba_df

    predict_btn.click(
        fn=on_predict,
        inputs=[inp_category, inp_brand, inp_color, inp_size, inp_price, inp_stock, inp_avail_for_reg],
        outputs=[out_avail_label, out_price_pred, out_proba_df],
    )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — AI PRODUCT ASSISTANT (RAG)
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), title="AI Product Assistant") as agent_page:

    gr.Markdown(
        "# AI Product Assistant\n"
        f"Powered by **Groq** (`{GROQ_MODEL}`) + **LangGraph** RAG\n\n"
        "Ask anything about the products in the catalogue — availability, prices, "
        "brands, recommendations, statistics, and more.  The agent retrieves "
        "relevant product records from the FAISS vector store before answering."
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Product Assistant",
                height=520,
                avatar_images=(
                    None,
                    "https://api.dicebear.com/8.x/bottts/svg?seed=product-bot",
                ),
                layout="bubble",
                placeholder="Ask a question to get started...",
            )
            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Ask about products …  e.g. 'What smartwatches are in stock?'",
                    show_label=False,
                    scale=5,
                    autofocus=True,
                    submit_btn=True,
                )
            with gr.Row():
                clear_btn = gr.Button("Clear chat", size="sm")

        with gr.Column(scale=1):
            gr.Markdown("### Example Questions")
            example_questions = [
                "What laptops are currently in stock?",
                "Show me products under $100 that are available.",
                "Which fitness equipment brands do you carry?",
                "Are there any discontinued smartphones?",
                "What are the most expensive products in the catalogue?",
                "Find me blue products in the clothing category.",
                "How many products are on backorder?",
                "Recommend a kitchen appliance under $300.",
            ]
            for q in example_questions:
                gr.Button(q, size="sm", variant="secondary").click(
                    fn=lambda question=q: question,
                    outputs=msg_box,
                )

            gr.Markdown("### Knowledge Base Info")
            _rag_info = gr.Markdown("⏳ Loading...")

    # ── Load handler — updates knowledge-base info panel ─────────────────
    def _load_rag():
        _await_ready()
        d = _store
        return gr.Markdown(
            f"- **Products indexed:** {len(d['df_rag']):,}\n"
            f"- **Embedding model:** `all-MiniLM-L6-v2`\n"
            f"- **LLM:** `{GROQ_MODEL}`\n"
            f"- **Retrieval:** top-6 semantic matches\n"
            f"- **Memory:** multi-turn per session\n"
        )

    agent_page.load(fn=_load_rag, outputs=[_rag_info])

    # Per-session unique ID — isolates LangGraph conversation memory
    session_id = gr.State(value=lambda: str(uuid.uuid4()))

    # ── Chat callbacks ────────────────────────────────────────────────────
    def user_submit(user_message: str, history: list, sid: str):
        """Optimistic update: append user message to history immediately."""
        if not user_message.strip():
            return history, "", sid
        return history + [{"role": "user", "content": user_message}], "", sid

    def bot_reply(history: list, sid: str):
        """
        Call the RAG agent and append its response.
        If init is still running, return a friendly wait message instead.
        """
        if not history:
            return history
        if not _ready.is_set():
            return history + [{
                "role": "assistant",
                "content": "⏳ Still initialising — please try again in a moment.",
            }]
        last_user_msg = history[-1]["content"]
        try:
            reply = chat_with_agent(_store["agent_app"], last_user_msg, thread_id=sid)
        except Exception as exc:
            reply = f"⚠️ Error communicating with the agent: {exc}"
        return history + [{"role": "assistant", "content": reply}]

    # Wire submit (Enter key / submit button)
    msg_box.submit(
        fn=user_submit,
        inputs=[msg_box, chatbot, session_id],
        outputs=[chatbot, msg_box, session_id],
        queue=False,
    ).then(
        fn=bot_reply,
        inputs=[chatbot, session_id],
        outputs=[chatbot],
    )

    # Clear button resets visible history and rotates thread_id
    def clear_chat():
        return [], str(uuid.uuid4())

    clear_btn.click(fn=clear_chat, outputs=[chatbot, session_id])


# ═════════════════════════════════════════════════════════════════════════════
# ASSEMBLE THE THREE PAGES INTO A SINGLE TABBED APP
# ═════════════════════════════════════════════════════════════════════════════

demo = gr.TabbedInterface(
    interface_list=[eda_page, ml_page, agent_page],
    tab_names=[
        "EDA Analysis",
        "Machine Learning",
        "AI Product Assistant",
    ],
    title=APP_TITLE,
)


if __name__ == "__main__":
    # Render (and most cloud platforms) inject a PORT environment variable.
    # Fall back to 7860 for local development.
    port = int(os.environ.get("PORT", 7860))

    print(f"\n[APP] Starting Gradio server on 0.0.0.0:{port} ...")
    print("[APP] Background initialisation running concurrently.\n")

    demo.launch(
        server_name="0.0.0.0",   # bind to all interfaces — required on Render
        server_port=port,
        share=False,
        show_error=True,
    )
