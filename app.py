"""Streamlit dashboard.  Run:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.data_preprocessing import DataError, load_dataset
from src.predict import load_best_model, predict_transactions

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
COLORS = {"Legitimate": "#2563eb", "Fraud": "#dc2626"}


@st.cache_data(show_spinner="Loading dataset...")
def get_data():
    frame = load_dataset()
    frame["Type"] = frame[config.TARGET].map({0: "Legitimate", 1: "Fraud"})
    frame["Hour"] = frame["Time"] / 3600
    return frame


def show_overview(frame):
    st.markdown("This project compares **five machine learning models** and **three "
                "training approaches** to find fraudulent credit card transactions. "
                "Fraud is very rare, so Recall, Precision, F1 and PR-AUC matter more "
                "than accuracy.")
    if frame is None:
        return
    frauds = int(frame[config.TARGET].sum())
    cards = st.columns(4)
    cards[0].metric("Transactions", f"{len(frame):,}")
    cards[1].metric("Fraud cases", f"{frauds:,}")
    cards[2].metric("Fraud rate", f"{frauds / len(frame):.3%}")
    cards[3].metric("Missing values", f"{int(frame[config.FEATURES].isna().sum().sum()):,}")
    counts = frame["Type"].value_counts().rename_axis("Type").reset_index(name="Count")
    st.plotly_chart(px.bar(counts, x="Type", y="Count", color="Type", log_y=True,
                           color_discrete_map=COLORS, title="Fraud vs legitimate (log scale)"))
    st.dataframe(frame[config.FEATURES + [config.TARGET]].head(10))


def show_exploration(frame):
    if frame is None:
        st.info("Add the dataset to see these charts.")
        return
    # All fraud rows plus a sample of legitimate rows keeps the browser fast.
    legit = frame[frame.Class == 0]
    view = pd.concat([frame[frame.Class == 1],
                      legit.sample(min(20000, len(legit)), random_state=config.RANDOM_STATE)])
    st.caption("Charts show all fraud rows and a sample of legitimate rows, "
               "each class scaled to its own total.")
    st.plotly_chart(px.histogram(view, x="Amount", color="Type", nbins=60, barmode="overlay",
                                 histnorm="probability", color_discrete_map=COLORS,
                                 title="Transaction amount"))
    st.plotly_chart(px.histogram(view, x="Hour", color="Type", nbins=48, barmode="overlay",
                                 histnorm="probability", color_discrete_map=COLORS,
                                 title="Hours since first transaction"))
    feature = st.selectbox("Compare a feature", config.PCA_FEATURES, index=13)
    st.plotly_chart(px.box(view, x="Type", y=feature, color="Type",
                           color_discrete_map=COLORS))
    heatmap = config.FIGURES_DIR / "correlation_heatmap.png"
    if heatmap.is_file():
        st.image(str(heatmap), caption="Correlation heatmap")
    else:
        st.info("Run `python src/exploratory_analysis.py` to create the heatmap.")


def show_performance():
    path = config.RESULTS_DIR / "model_comparison.csv"
    if not path.is_file():
        st.info("No results yet. Run `python src/train_models.py`.")
        return
    table = pd.read_csv(path)
    try:
        _, info = load_best_model()
        st.success(f"Best model: {info['model_label']} with {info['approach_label']}")
        if info["quick_mode"]:
            st.warning("These results are from QUICK mode. Run the full training.")
    except DataError as error:
        st.warning(str(error))
    metrics = ["recall", "precision", "f1", "pr_auc", "roc_auc", "accuracy"]
    st.dataframe(table[["model", "approach", *metrics]], hide_index=True)
    metric = st.selectbox("Metric", metrics, index=3)
    st.plotly_chart(px.bar(table, x="model", y=metric, color="approach", barmode="group",
                           range_y=[0, 1]))

    st.subheader("Confusion matrix")
    left, right = st.columns(2)
    model = left.selectbox("Model", sorted(table.model.unique()))
    approach = right.selectbox("Approach", table[table.model == model].approach.unique())
    row = table[(table.model == model) & (table.approach == approach)].iloc[0]
    names = ["Legitimate", "Fraud"]
    st.plotly_chart(px.imshow([[row.tn, row.fp], [row.fn, row.tp]], x=names, y=names,
                              text_auto=True, color_continuous_scale="Blues",
                              labels={"x": "Predicted", "y": "Actual"}))


def show_results(result):
    frauds = int((result.prediction == "Fraud").sum())
    if len(result) == 1:
        text = f"{result.prediction.iloc[0]} (risk score {result.risk_score.iloc[0]:.2f}/100)"
        (st.error if frauds else st.success)(text)
    else:
        st.write(f"{frauds} of {len(result)} transactions flagged as fraud.")
    st.dataframe(result, hide_index=True)


def show_prediction():
    try:
        pipeline, info = load_best_model()
    except DataError as error:
        st.info(str(error))
        return
    st.caption(f"Model: {info['model_label']} ({info['approach_label']}). "
               "The risk score is not a real-world probability.")
    source = st.radio("Input", ["Sample transaction", "Manual entry", "Upload CSV"],
                      horizontal=True)
    try:
        if source == "Upload CSV":
            upload = st.file_uploader("CSV with Time, V1-V28, Amount", type="csv")
            if upload:
                show_results(predict_transactions(pipeline, pd.read_csv(upload)))
            return
        values = {name: 0.0 for name in config.FEATURES}
        if source == "Sample transaction":
            path = config.RESULTS_DIR / "sample_transactions.csv"
            if not path.is_file():
                st.info("Run the evaluation first to create samples.")
                return
            samples = pd.read_csv(path)
            number = st.selectbox("Choose a test transaction", range(len(samples)),
                                  format_func=lambda i: f"#{i + 1}: {samples.Amount[i]:.2f}")
            st.write("Actual label:", "Fraud" if samples.Class[number] == 1 else "Legitimate")
            frame = samples.iloc[[number]]
        else:
            left, right = st.columns(2)
            values["Time"] = left.number_input("Time (seconds)", min_value=0.0)
            values["Amount"] = right.number_input("Amount", min_value=0.0, value=100.0)
            with st.expander("PCA features V1-V28 (anonymised, default 0)"):
                columns = st.columns(4)
                for i, name in enumerate(config.PCA_FEATURES):
                    values[name] = columns[i % 4].number_input(name, value=0.0, format="%.4f")
            frame = pd.DataFrame([values])
        if st.button("Check transaction", type="primary"):
            show_results(predict_transactions(pipeline, frame))
    except (DataError, pd.errors.ParserError, pd.errors.EmptyDataError,
            UnicodeDecodeError) as error:
        st.error(str(error))


def main():
    st.title("💳 Credit Card Fraud Detection")
    try:
        frame = get_data()
    except DataError as error:
        frame = None
        st.error(str(error))

    tabs = st.tabs(["Overview", "Explore data", "Model performance", "Predict"])
    with tabs[0]:
        show_overview(frame)
    with tabs[1]:
        show_exploration(frame)
    with tabs[2]:
        show_performance()
    with tabs[3]:
        show_prediction()

    st.sidebar.header("About")
    st.sidebar.markdown(
        "**Developer:** Lakshy Choudhary\n\n"
        "[GitHub](https://github.com/Lakshy-7) · "
        "[Portfolio](https://portfolio-app-iaoh.vercel.app/)\n\n"
        f"[Dataset: ULB Machine Learning Group]({config.DATASET_URL})")


main()
