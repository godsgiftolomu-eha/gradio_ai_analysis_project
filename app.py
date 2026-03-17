"""
app.py — Product Analytics & AI Assistant  (Gradio frontend)
=============================================================
Three standalone pages, each in its own gr.Blocks, assembled into a
TabbedInterface:

  Page 1 ─ 📊 EDA Analysis
            Interactive charts exploring price, stock, categories, brands,
            colours, sizes, availability, and feature correlations.

  Page 2 ─ 🤖 Machine Learning
            Availability classification (6 classes) and Price regression,
            with model comparison, feature importance, confusion matrix,
            actual-vs-predicted scatter, and a live prediction form.

  Page 3 ─ 💬 AI Product Assistant
            LangGraph + Groq RAG chatbot that answers natural-language
            questions about the product catalogue.

Run
---
    python app.py
    # or: gradio app.py
"""

import uuid
import warnings
warnings.filterwarnings("ignore")

import gradio as gr
import pandas as pd

# ─── Project modules ────────────────────────────────────────────────────────
from config      import RAW_CSV_PATH, RAG_CSV_PATH, APP_TITLE, APP_DESCRIPTION, GROQ_MODEL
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
from ml_pipeline import (
    run_full_pipeline, predict_availability, predict_price,
)
from rag_agent import initialize_rag, chat_with_agent


# ═════════════════════════════════════════════════════════════════════════════
# STARTUP — runs once; results are cached in module-level variables
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print(f"  {APP_TITLE}")
print("=" * 60)

# 1. Load data ────────────────────────────────────────────────────────────────
print("\n[APP] Loading dataset ...")
df = load_data(RAW_CSV_PATH)
summary_df = get_summary_stats(df)

# 2. Create the PII-free RAG subset (saves to disk once) ─────────────────────
df_rag = create_rag_subset(df, RAG_CSV_PATH)

# 3. Pre-generate all EDA figures ─────────────────────────────────────────────
print("\n[APP] Generating EDA figures ...")
fig_price_dist      = plot_price_distribution(df)
fig_stock_dist      = plot_stock_distribution(df)
fig_price_range     = plot_price_range_distribution(df)
fig_category        = plot_category_analysis(df)
fig_availability    = plot_availability_breakdown(df)
fig_price_by_cat    = plot_price_by_category(df)
fig_price_vs_avail  = plot_price_vs_availability(df)
fig_top_brands      = plot_top_brands(df, n=20)
fig_top_colors      = plot_top_colors(df, n=20)
fig_size_dist       = plot_size_distribution(df)
fig_corr_heatmap    = plot_correlation_heatmap(df)
fig_price_stock     = plot_price_stock_scatter(df)
fig_avg_per_avail   = plot_avg_price_per_availability(df)
fig_cat_avail_heat  = plot_category_availability_heatmap(df)
print("[APP] EDA figures ready.")

# 4. Run ML pipeline ──────────────────────────────────────────────────────────
print("\n[APP] Training ML models (this may take ~30 s) ...")
ml = run_full_pipeline(df)
encoders = ml["encoders"]

# Convenience helpers for the Gradio dropdowns
_all_categories  = sorted(df["Category"].unique().tolist())
_all_brands      = sorted(df["Brand"].unique().tolist())
_all_colors      = sorted(df["Color"].unique().tolist())
_all_sizes       = sorted(df["Size"].unique().tolist())
_all_avail_opts  = sorted(df["Availability"].unique().tolist())

# Build a tidy results table for display
def _clf_results_df() -> pd.DataFrame:
    rows = [
        {"Model": m, **metrics}
        for m, metrics in ml["clf_results"].items()
    ]
    return pd.DataFrame(rows)

def _reg_results_df() -> pd.DataFrame:
    rows = [
        {"Model": m, **metrics}
        for m, metrics in ml["reg_results"].items()
    ]
    return pd.DataFrame(rows)

# 5. Build RAG agent ──────────────────────────────────────────────────────────
print("\n[APP] Building RAG knowledge base + agent ...")
agent_app, _ = initialize_rag(RAG_CSV_PATH)
print("[APP] All components ready - launching Gradio ...\n")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — EDA ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), title="EDA Analysis") as eda_page:

    gr.Markdown(f"# 📊 Exploratory Data Analysis\n{APP_DESCRIPTION}")

    # ── Overview tab ─────────────────────────────────────────────────────────
    with gr.Tabs():
        with gr.Tab("🗂️ Data Overview"):
            gr.Markdown("### Dataset at a Glance")
            with gr.Row():
                gr.Markdown(
                    f"**Rows:** {len(df):,}  |  **Columns:** {df.shape[1]}  |  "
                    f"**Missing values:** {df.isnull().sum().sum()}  |  "
                    f"**Categories:** {df['Category'].nunique()}  |  "
                    f"**Brands:** {df['Brand'].nunique()}"
                )
            gr.Markdown("#### Column Summary")
            gr.Dataframe(
                value=summary_df,
                label="Column statistics",
                wrap=True,
            )
            gr.Markdown("#### Sample Records (first 20)")
            gr.Dataframe(
                value=df.head(20),
                label="Raw data preview",
                wrap=True,
            )

        # ── Price & Stock ─────────────────────────────────────────────────────
        with gr.Tab("💰 Price & Stock"):
            gr.Markdown("### Price & Stock Distribution Analysis")
            with gr.Row():
                gr.Plot(value=fig_price_dist,  label="Price Distribution")
            with gr.Row():
                gr.Plot(value=fig_stock_dist,  label="Stock Distribution")
            with gr.Row():
                gr.Plot(value=fig_price_range, label="Price Tier Breakdown")
                gr.Plot(value=fig_price_stock, label="Price vs. Stock Scatter")

        # ── Availability ──────────────────────────────────────────────────────
        with gr.Tab("📦 Availability"):
            gr.Markdown("### Product Availability Analysis")
            with gr.Row():
                gr.Plot(value=fig_availability,   label="Availability Breakdown")
            with gr.Row():
                gr.Plot(value=fig_price_vs_avail, label="Price by Availability")
                gr.Plot(value=fig_avg_per_avail,  label="Avg Price & Stock by Availability")

        # ── Categories ────────────────────────────────────────────────────────
        with gr.Tab("🏷️ Categories"):
            gr.Markdown("### Category-Level Analysis")
            with gr.Row():
                gr.Plot(value=fig_category,     label="Products per Category")
            with gr.Row():
                gr.Plot(value=fig_price_by_cat, label="Price Distribution by Category")
            with gr.Row():
                gr.Plot(value=fig_cat_avail_heat, label="Category × Availability Heatmap")

        # ── Brands, Colors & Sizes ────────────────────────────────────────────
        with gr.Tab("🎨 Brands & Attributes"):
            gr.Markdown("### Brand, Colour & Size Analysis")
            with gr.Row():
                gr.Plot(value=fig_top_brands, label="Top 20 Brands")
                gr.Plot(value=fig_top_colors, label="Top 20 Colours")
            with gr.Row():
                gr.Plot(value=fig_size_dist,    label="Size Distribution")
                gr.Plot(value=fig_corr_heatmap, label="Feature Correlation Heatmap")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MACHINE LEARNING
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), title="Machine Learning") as ml_page:

    gr.Markdown(
        "# 🤖 Machine Learning Analysis\n"
        "Two supervised learning tasks on the product dataset:\n"
        "- **Classification** — predict Availability status (6 classes)\n"
        "- **Regression** — predict Price in USD\n"
        "\nFeature engineering: frequency-encoded Brand & Color, "
        "label-encoded Size, one-hot-encoded Category."
    )

    with gr.Tabs():

        # ── Classification ────────────────────────────────────────────────────
        with gr.Tab("🔢 Availability Classification"):
            gr.Markdown(
                f"### Predicting Availability Status  "
                f"_(best model: **{ml['clf_name']}**)_"
            )
            gr.Markdown("#### Model Comparison")
            with gr.Row():
                gr.Dataframe(
                    value=_clf_results_df(),
                    label="Classification metrics (test set)",
                )
            with gr.Row():
                gr.Plot(
                    value=ml["figures"]["clf_comparison"],
                    label="Model Comparison",
                )
            gr.Markdown(f"#### {ml['clf_name']} — Feature Importances")
            with gr.Row():
                gr.Plot(
                    value=ml["figures"]["clf_feat_importance"],
                    label="Feature Importance",
                )
            gr.Markdown(f"#### {ml['clf_name']} — Confusion Matrix")
            with gr.Row():
                gr.Plot(
                    value=ml["figures"]["clf_confusion_matrix"],
                    label="Confusion Matrix",
                )

        # ── Regression ────────────────────────────────────────────────────────
        with gr.Tab("📈 Price Regression"):
            gr.Markdown(
                f"### Predicting Product Price (USD)  "
                f"_(best model: **{ml['reg_name']}**)_"
            )
            gr.Markdown("#### Model Comparison")
            with gr.Row():
                gr.Dataframe(
                    value=_reg_results_df(),
                    label="Regression metrics (test set)",
                )
            with gr.Row():
                gr.Plot(
                    value=ml["figures"]["reg_comparison"],
                    label="Model Comparison",
                )
            gr.Markdown(f"#### {ml['reg_name']} — Feature Importances")
            with gr.Row():
                gr.Plot(
                    value=ml["figures"]["reg_feat_importance"],
                    label="Feature Importance",
                )
            gr.Markdown(f"#### {ml['reg_name']} — Actual vs. Predicted")
            with gr.Row():
                gr.Plot(
                    value=ml["figures"]["reg_actual_vs_pred"],
                    label="Actual vs. Predicted",
                )

        # ── Live Prediction ───────────────────────────────────────────────────
        with gr.Tab("🎯 Live Prediction"):
            gr.Markdown(
                "### Live Prediction Form\n"
                "Fill in the product attributes below and click **Predict** "
                "to get an instant Availability prediction and an estimated Price."
            )

            with gr.Row():
                # ── Input column ─────────────────────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("#### Product Attributes")
                    inp_category = gr.Dropdown(
                        choices=_all_categories, label="Category", value=_all_categories[0]
                    )
                    inp_brand = gr.Dropdown(
                        choices=_all_brands, label="Brand", value=_all_brands[0]
                    )
                    inp_color = gr.Dropdown(
                        choices=_all_colors, label="Colour", value=_all_colors[0]
                    )
                    inp_size = gr.Dropdown(
                        choices=_all_sizes, label="Size", value=_all_sizes[0]
                    )
                    inp_price = gr.Slider(
                        minimum=1, maximum=999, step=1, value=300,
                        label="Price (USD)  ← used for availability prediction",
                    )
                    inp_stock = gr.Slider(
                        minimum=1, maximum=999, step=1, value=200,
                        label="Stock (units)",
                    )
                    inp_avail_for_reg = gr.Dropdown(
                        choices=_all_avail_opts, label="Availability  ← used for price prediction",
                        value="in_stock",
                    )
                    predict_btn = gr.Button("🔮 Predict", variant="primary", size="lg")

                # ── Output column ─────────────────────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("#### Predictions")
                    out_avail_label = gr.Textbox(
                        label="Predicted Availability", interactive=False
                    )
                    out_price_pred = gr.Textbox(
                        label="Predicted Price (USD)", interactive=False
                    )
                    gr.Markdown("#### Availability Probabilities")
                    out_proba_df = gr.Dataframe(
                        label="Class probabilities", wrap=True, interactive=False
                    )

            # ── Callback ──────────────────────────────────────────────────────
            def on_predict(category, brand, color, size, price, stock, avail_for_reg):
                """
                Runs both models on the user's inputs and formats results
                for the three output components.
                """
                # Availability classification
                pred_label, proba_map = predict_availability(
                    category=category,
                    price=float(price),
                    stock=int(stock),
                    brand=brand,
                    color=color,
                    size=size,
                    ml_artifacts=ml,
                )

                # Price regression
                pred_price = predict_price(
                    category=category,
                    stock=int(stock),
                    brand=brand,
                    color=color,
                    size=size,
                    availability=avail_for_reg,
                    ml_artifacts=ml,
                )

                # Format probability table
                proba_df = (
                    pd.DataFrame(
                        list(proba_map.items()),
                        columns=["Availability Status", "Probability"],
                    )
                    .sort_values("Probability", ascending=False)
                    .reset_index(drop=True)
                )
                proba_df["Probability"] = proba_df["Probability"].map("{:.2%}".format)

                return (
                    pred_label,
                    f"${pred_price:.2f} USD",
                    proba_df,
                )

            predict_btn.click(
                fn=on_predict,
                inputs=[
                    inp_category, inp_brand, inp_color, inp_size,
                    inp_price, inp_stock, inp_avail_for_reg,
                ],
                outputs=[out_avail_label, out_price_pred, out_proba_df],
            )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — AI PRODUCT ASSISTANT (RAG)
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), title="AI Product Assistant") as agent_page:

    gr.Markdown(
        "# 💬 AI Product Assistant\n"
        "Powered by **Groq** (`llama-3.3-70b-versatile`) + **LangGraph** RAG\n\n"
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
                buttons=["copy", "copy_all"],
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
                clear_btn = gr.Button("🗑️ Clear chat", size="sm")

        with gr.Column(scale=1):
            gr.Markdown("### 💡 Example Questions")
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

            gr.Markdown("### 🔍 Knowledge Base Info")
            gr.Markdown(
                f"- **Products indexed:** {len(df_rag):,}\n"
                f"- **Embedding model:** `all-MiniLM-L6-v2`\n"
                f"- **LLM:** `{GROQ_MODEL}`\n"  # noqa: F821 — GROQ_MODEL imported via config
                f"- **Retrieval:** top-6 semantic matches\n"
                f"- **Memory:** multi-turn per session\n"
            )

    # Per-session unique ID stored in gr.State — isolates conversation history
    session_id = gr.State(value=lambda: str(uuid.uuid4()))

    # ── Chat callbacks ────────────────────────────────────────────────────────
    def user_submit(user_message: str, history: list, sid: str):
        """
        Append the user message to history immediately (optimistic update),
        then return empty textbox so the user sees their message right away.
        """
        if not user_message.strip():
            return history, "", sid
        history = history + [{"role": "user", "content": user_message}]
        return history, "", sid

    def bot_reply(history: list, sid: str):
        """
        Send the latest user message to the RAG agent and append the reply.
        The LangGraph MemorySaver uses ``sid`` as the thread_id so each
        browser session maintains its own conversation context.
        """
        if not history:
            return history
        last_user_msg = history[-1]["content"]
        try:
            reply = chat_with_agent(agent_app, last_user_msg, thread_id=sid)
        except Exception as exc:
            reply = f"⚠️ Error communicating with the agent: {exc}"
        history = history + [{"role": "assistant", "content": reply}]
        return history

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

    # Clear button resets only the visible chat history;
    # LangGraph memory is per-thread so the old thread becomes unreachable
    def clear_chat():
        return [], str(uuid.uuid4())

    clear_btn.click(fn=clear_chat, outputs=[chatbot, session_id])


# ═════════════════════════════════════════════════════════════════════════════
# ASSEMBLE THE THREE PAGES INTO A SINGLE TABBED APP
# ═════════════════════════════════════════════════════════════════════════════

demo = gr.TabbedInterface(
    interface_list=[eda_page, ml_page, agent_page],
    tab_names=[
        "📊 EDA Analysis",
        "🤖 Machine Learning",
        "💬 AI Product Assistant",
    ],
    title=APP_TITLE,
)


if __name__ == "__main__":
    import os

    # Render (and most cloud platforms) inject a PORT environment variable.
    # Fall back to 7860 for local development.
    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",   # bind to all interfaces — required on Render
        server_port=port,
        share=False,
        show_error=True,
    )
