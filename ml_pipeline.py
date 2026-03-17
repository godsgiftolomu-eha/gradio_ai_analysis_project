"""
ml_pipeline.py — Machine Learning Pipeline Module
===================================================
Covers the full ML lifecycle for the Product dataset:

  1. Feature Engineering
     • Frequency-encode high-cardinality columns (Brand, Color)
     • Label-encode ordinal / low-cardinality columns (Size, Availability)
     • One-hot-encode Category (34 levels → binary columns)
     • Derive a Price_Range label (Budget / Mid-Range / Premium)

  2. Classification  →  predict Availability status (6 classes)
     Models: Logistic Regression, Random Forest, Gradient Boosting

  3. Regression      →  predict Price (continuous, USD)
     Models: Ridge Regression, Random Forest, Gradient Boosting

  4. Visualisation   →  Plotly figures returned for embedding in Gradio

  5. Live Prediction →  helper functions used by the Gradio input form
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
)

from config import TEST_SIZE, RANDOM_STATE, N_ESTIMATORS

# ─────────────────────────── Shared style ────────────────────────────────────
_TEMPLATE = "plotly_white"
_FONT = "Inter, sans-serif"

def _base_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, family=_FONT)),
        height=height,
        template=_TEMPLATE,
        margin=dict(l=55, r=30, t=65, b=55),
        font=dict(family=_FONT, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# 1. FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Transform the raw product DataFrame into ML-ready features.

    Encoding strategy
    -----------------
    • Brand  (996 unique) → frequency encoding  (replaces brand with its count)
    • Color  (140 unique) → frequency encoding
    • Size   (18 unique)  → label encoding       (arbitrary integer mapping)
    • Category (34 unique)→ one-hot encoding     (34 binary columns)
    • Availability        → label encoding       (used as regression feature
                                                   and can be the clf target)

    Returns
    -------
    df_ml     : DataFrame with all original + engineered columns
    encoders  : dict holding the fitted encoders and column lists needed
                for transforming new/unseen data at prediction time
    """
    df_ml = df.copy()
    encoders: dict = {}

    # ── Frequency encoding ────────────────────────────────────────────────
    for col in ("Brand", "Color"):
        freq_map = df_ml[col].value_counts().to_dict()
        df_ml[f"{col}_freq"] = df_ml[col].map(freq_map).fillna(1).astype(int)
        encoders[f"{col}_freq_map"] = freq_map          # saved for live prediction

    # ── Label encoding: Size ──────────────────────────────────────────────
    le_size = LabelEncoder()
    df_ml["Size_encoded"] = le_size.fit_transform(df_ml["Size"])
    encoders["Size_le"] = le_size

    # ── Label encoding: Availability (also used as clf target) ───────────
    le_avail = LabelEncoder()
    df_ml["Availability_encoded"] = le_avail.fit_transform(df_ml["Availability"])
    encoders["Availability_le"] = le_avail

    # ── One-hot encoding: Category ────────────────────────────────────────
    cat_dummies = pd.get_dummies(df_ml["Category"], prefix="Cat", dtype=int)
    df_ml = pd.concat([df_ml, cat_dummies], axis=1)
    encoders["category_columns"] = cat_dummies.columns.tolist()

    # ── Derived price-range label (for display / EDA cross-use) ──────────
    df_ml["Price_Range"] = pd.cut(
        df_ml["Price"],
        bins=[0, 250, 600, 1_000],
        labels=["Budget", "Mid-Range", "Premium"],
    ).astype(str)

    print(f"[ML] Feature matrix shape after engineering: {df_ml.shape}")
    return df_ml, encoders


def _classification_features(df_ml: pd.DataFrame, encoders: dict) -> tuple:
    """
    Assemble X (features) and y (target) for Availability classification.

    Features used
    -------------
    Price, Stock, Brand_freq, Color_freq, Size_encoded, + 34 Category columns
    """
    feature_cols = (
        ["Price", "Stock", "Brand_freq", "Color_freq", "Size_encoded"]
        + encoders["category_columns"]
    )
    X = df_ml[feature_cols].values
    y = df_ml["Availability_encoded"].values
    return X, y, feature_cols


def _regression_features(df_ml: pd.DataFrame, encoders: dict) -> tuple:
    """
    Assemble X (features) and y (target) for Price regression.

    Availability_encoded is included as a feature because availability
    status may carry a weak but real signal about pricing strategy.
    """
    feature_cols = (
        ["Stock", "Brand_freq", "Color_freq", "Size_encoded", "Availability_encoded"]
        + encoders["category_columns"]
    )
    X = df_ml[feature_cols].values
    y = df_ml["Price"].values
    return X, y, feature_cols


# ═════════════════════════════════════════════════════════════════════════════
# 2. MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def _train_classifiers(
    X_train, X_test, y_train, y_test
) -> tuple[dict, dict]:
    """
    Train three classifiers and return evaluation metrics + fitted models.

    Returns
    -------
    results : {model_name: {"Accuracy": ..., "F1 (Weighted)": ..., "F1 (Macro)": ...}}
    models  : {model_name: fitted_sklearn_model}
    """
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=500, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE
        ),
    }

    results, models = {}, {}
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        results[name] = {
            "Accuracy":      round(accuracy_score(y_test, y_pred), 4),
            "F1 (Weighted)": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
            "F1 (Macro)":    round(f1_score(y_test, y_pred, average="macro",    zero_division=0), 4),
        }
        models[name] = clf
        print(f"  [CLF] {name:25s}  acc={results[name]['Accuracy']:.4f}  "
              f"f1_w={results[name]['F1 (Weighted)']:.4f}")
    return results, models


def _train_regressors(
    X_train, X_test, y_train, y_test
) -> tuple[dict, dict]:
    """
    Train three regressors and return evaluation metrics + fitted models.

    Returns
    -------
    results : {model_name: {"RMSE": ..., "MAE": ..., "R²": ...}}
    models  : {model_name: fitted_sklearn_model}
    """
    regressors = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest":    RandomForestRegressor(
            n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE
        ),
    }

    results, models = {}, {}
    for name, reg in regressors.items():
        reg.fit(X_train, y_train)
        y_pred = reg.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae  = float(mean_absolute_error(y_test, y_pred))
        r2   = float(r2_score(y_test, y_pred))
        results[name] = {
            "RMSE": round(rmse, 2),
            "MAE":  round(mae,  2),
            "R²":   round(r2,   4),
        }
        models[name] = reg
        print(f"  [REG] {name:25s}  RMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.4f}")
    return results, models


# ═════════════════════════════════════════════════════════════════════════════
# 3. VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(
    model, feature_names: list, model_name: str, top_n: int = 20
) -> go.Figure:
    """
    Horizontal bar chart of the top-N feature importances.
    Only applicable to tree-based models (Random Forest / Gradient Boosting).
    Returns an empty figure with a message for linear models.
    """
    if not hasattr(model, "feature_importances_"):
        fig = go.Figure()
        fig.add_annotation(
            text="Feature importances not available for this model type.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        )
        return _base_layout(fig, f"{model_name} — Feature Importance")

    importances = model.feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .sort_values("Importance", ascending=True)   # ascending → top bar at top
    )

    fig = px.bar(
        fi_df,
        x="Importance", y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Teal",
        text=fi_df["Importance"].round(4),
        labels={"Importance": "Importance Score", "Feature": ""},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False)

    return _base_layout(fig, f"{model_name} — Top {top_n} Feature Importances", height=550)


def plot_confusion_matrix(
    y_test, y_pred, label_names: list, title: str
) -> go.Figure:
    """
    Annotated heatmap of the confusion matrix.
    Rows = Actual class, Columns = Predicted class.
    """
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(
        cm,
        x=label_names, y=label_names,
        color_continuous_scale="Blues",
        text_auto=True,
        aspect="auto",
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
    )
    fig.update_xaxes(tickangle=-30)
    fig.update_traces(textfont_size=11)

    return _base_layout(fig, title, height=480)


def plot_model_comparison_clf(results: dict) -> go.Figure:
    """
    Grouped bar chart comparing Accuracy, F1 (Weighted), F1 (Macro)
    for the three classifiers.
    """
    rows = [
        {"Model": model, "Metric": metric, "Score": score}
        for model, metrics in results.items()
        for metric, score in metrics.items()
    ]
    df_cmp = pd.DataFrame(rows)

    fig = px.bar(
        df_cmp, x="Model", y="Score", color="Metric",
        barmode="group",
        text=df_cmp["Score"].round(4),
        color_discrete_sequence=["#636EFA", "#EF553B", "#00CC96"],
        labels={"Score": "Score (0–1)"},
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, 1.1])

    return _base_layout(fig, "Classification Model Comparison", height=420)


def plot_model_comparison_reg(results: dict) -> go.Figure:
    """
    Grouped bar chart comparing RMSE and MAE for the three regressors.
    R² is shown on a separate sub-panel because its scale differs.
    """
    rows_err, rows_r2 = [], []
    for model, metrics in results.items():
        rows_err.append({"Model": model, "Metric": "RMSE", "Value": metrics["RMSE"]})
        rows_err.append({"Model": model, "Metric": "MAE",  "Value": metrics["MAE"]})
        rows_r2.append( {"Model": model, "R²": metrics["R²"]})

    df_err = pd.DataFrame(rows_err)
    df_r2  = pd.DataFrame(rows_r2)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Error Metrics (lower = better)", "R² Score (higher = better)"],
        column_widths=[0.6, 0.4],
    )

    colours = {"RMSE": "#EF553B", "MAE": "#636EFA"}
    for metric, grp in df_err.groupby("Metric"):
        fig.add_trace(
            go.Bar(
                x=grp["Model"], y=grp["Value"],
                name=metric, marker_color=colours[metric],
                text=grp["Value"].round(2), textposition="outside",
            ),
            row=1, col=1,
        )

    fig.add_trace(
        go.Bar(
            x=df_r2["Model"], y=df_r2["R²"],
            name="R²", marker_color="#00CC96",
            text=df_r2["R²"].round(4), textposition="outside",
        ),
        row=1, col=2,
    )

    fig.update_yaxes(title_text="USD",        row=1, col=1)
    fig.update_yaxes(title_text="R² Score",   row=1, col=2, range=[0, 1.1])

    return _base_layout(fig, "Regression Model Comparison", height=420)


def plot_actual_vs_predicted(y_test, y_pred, model_name: str) -> go.Figure:
    """
    Scatter plot of actual vs. predicted prices.
    The red dashed diagonal represents a perfect predictor.
    """
    fig = px.scatter(
        x=y_test, y=y_pred,
        labels={"x": "Actual Price (USD)", "y": "Predicted Price (USD)"},
        opacity=0.55,
        color_discrete_sequence=["#636EFA"],
    )
    # Perfect-prediction reference line
    lo, hi = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
    fig.add_shape(
        type="line", x0=lo, y0=lo, x1=hi, y1=hi,
        line=dict(color="red", dash="dash", width=2),
    )
    fig.add_annotation(
        x=hi * 0.85, y=hi * 0.9,
        text="Perfect prediction", showarrow=False,
        font=dict(color="red", size=11),
    )

    return _base_layout(fig, f"{model_name} — Actual vs. Predicted Price", height=450)


# ═════════════════════════════════════════════════════════════════════════════
# 4. MASTER PIPELINE RUNNER
# ═════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(df: pd.DataFrame) -> dict:
    """
    Execute the complete ML pipeline end-to-end.

    Steps
    -----
    1. Feature engineering
    2. Train / evaluate classifiers  (Availability prediction)
    3. Train / evaluate regressors   (Price prediction)
    4. Identify best model for each task
    5. Generate all Plotly visualisation figures

    Returns
    -------
    A single dict with keys:
        clf_results    – {model_name: {metric: score}}
        reg_results    – {model_name: {metric: score}}
        figures        – {chart_name: go.Figure}
        best_clf       – best fitted sklearn classifier
        best_reg       – best fitted sklearn regressor
        clf_name       – name of the best classifier
        reg_name       – name of the best regressor
        clf_features   – ordered list of feature column names for classification
        reg_features   – ordered list of feature column names for regression
        encoders       – fitted encoding artefacts (for live prediction)
        df_ml          – feature-engineered DataFrame
        X_test_c       – classification test features  (for confusion matrix)
        y_test_c       – classification test labels
        X_test_r       – regression test features
        y_test_r       – regression test labels
    """
    print("[ML] Starting full pipeline ...")

    # ── Step 1: Feature engineering ──────────────────────────────────────
    df_ml, encoders = engineer_features(df)

    # ── Step 2: Classification ────────────────────────────────────────────
    X_c, y_c, clf_features = _classification_features(df_ml, encoders)
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_c, y_c,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_c,       # preserve class proportions in both splits
    )
    print(f"[ML] Classification split: {len(X_train_c)} train / {len(X_test_c)} test")
    clf_results, clf_models = _train_classifiers(X_train_c, X_test_c, y_train_c, y_test_c)

    # ── Step 3: Regression ────────────────────────────────────────────────
    X_r, y_r, reg_features = _regression_features(df_ml, encoders)
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_r, y_r, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"[ML] Regression split:     {len(X_train_r)} train / {len(X_test_r)} test")
    reg_results, reg_models = _train_regressors(X_train_r, X_test_r, y_train_r, y_test_r)

    # ── Step 4: Best models ───────────────────────────────────────────────
    best_clf_name = max(clf_results, key=lambda k: clf_results[k]["Accuracy"])
    best_reg_name = min(reg_results, key=lambda k: reg_results[k]["RMSE"])
    best_clf = clf_models[best_clf_name]
    best_reg = reg_models[best_reg_name]

    y_pred_clf = best_clf.predict(X_test_c)
    y_pred_reg = best_reg.predict(X_test_r)

    avail_labels = encoders["Availability_le"].classes_.tolist()

    print(f"[ML] Best classifier: {best_clf_name}")
    print(f"[ML] Best regressor:  {best_reg_name}")

    # ── Step 5: Figures ───────────────────────────────────────────────────
    figures = {
        # Classification charts
        "clf_comparison":      plot_model_comparison_clf(clf_results),
        "clf_feat_importance": plot_feature_importance(best_clf, clf_features, best_clf_name),
        "clf_confusion_matrix": plot_confusion_matrix(
            y_test_c, y_pred_clf, avail_labels,
            f"Confusion Matrix — {best_clf_name} (Availability prediction)"
        ),
        # Regression charts
        "reg_comparison":      plot_model_comparison_reg(reg_results),
        "reg_feat_importance": plot_feature_importance(best_reg, reg_features, best_reg_name),
        "reg_actual_vs_pred":  plot_actual_vs_predicted(y_test_r, y_pred_reg, best_reg_name),
    }

    print("[ML] Pipeline complete.")

    return {
        "clf_results":   clf_results,
        "reg_results":   reg_results,
        "figures":       figures,
        "best_clf":      best_clf,
        "best_reg":      best_reg,
        "clf_name":      best_clf_name,
        "reg_name":      best_reg_name,
        "clf_features":  clf_features,
        "reg_features":  reg_features,
        "encoders":      encoders,
        "df_ml":         df_ml,
        "X_test_c":      X_test_c,
        "y_test_c":      y_test_c,
        "X_test_r":      X_test_r,
        "y_test_r":      y_test_r,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 5. LIVE PREDICTION HELPERS (used by the Gradio prediction form)
# ═════════════════════════════════════════════════════════════════════════════

def predict_availability(
    category: str, price: float, stock: int,
    brand: str, color: str, size: str,
    ml_artifacts: dict,
) -> tuple[str, dict]:
    """
    Predict the availability status for a single user-supplied product.

    Parameters
    ----------
    category, price, stock, brand, color, size : user input values
    ml_artifacts : the dict returned by run_full_pipeline()

    Returns
    -------
    (predicted_label, {label: probability}) tuple
    """
    encoders     = ml_artifacts["encoders"]
    clf          = ml_artifacts["best_clf"]
    clf_features = ml_artifacts["clf_features"]

    # Build a single-row DataFrame mirroring the training feature set
    row: dict = {
        "Price":            float(price),
        "Stock":            float(stock),
        "Brand_freq":       float(encoders["Brand_freq_map"].get(brand, 1)),
        "Color_freq":       float(encoders["Color_freq_map"].get(color, 1)),
        "Size_encoded":     float(
            encoders["Size_le"].transform([size])[0]
            if size in encoders["Size_le"].classes_
            else 0
        ),
    }

    # One-hot columns for Category
    for col in encoders["category_columns"]:
        row[col] = 1 if col == f"Cat_{category}" else 0

    X_new = pd.DataFrame([row])[clf_features]

    pred_enc   = clf.predict(X_new)[0]
    pred_label = encoders["Availability_le"].inverse_transform([pred_enc])[0]

    proba_arr = clf.predict_proba(X_new)[0]
    proba_map = {
        encoders["Availability_le"].inverse_transform([i])[0]: round(float(p), 4)
        for i, p in enumerate(proba_arr)
    }

    return pred_label, proba_map


def predict_price(
    category: str, stock: int,
    brand: str, color: str, size: str, availability: str,
    ml_artifacts: dict,
) -> float:
    """
    Predict the price for a single user-supplied product.

    Returns
    -------
    float — predicted price in USD
    """
    encoders     = ml_artifacts["encoders"]
    reg          = ml_artifacts["best_reg"]
    reg_features = ml_artifacts["reg_features"]

    row: dict = {
        "Stock":                float(stock),
        "Brand_freq":           float(encoders["Brand_freq_map"].get(brand, 1)),
        "Color_freq":           float(encoders["Color_freq_map"].get(color, 1)),
        "Size_encoded":         float(
            encoders["Size_le"].transform([size])[0]
            if size in encoders["Size_le"].classes_
            else 0
        ),
        "Availability_encoded": float(
            encoders["Availability_le"].transform([availability])[0]
            if availability in encoders["Availability_le"].classes_
            else 0
        ),
    }

    for col in encoders["category_columns"]:
        row[col] = 1 if col == f"Cat_{category}" else 0

    X_new = pd.DataFrame([row])[reg_features]
    return round(float(reg.predict(X_new)[0]), 2)
