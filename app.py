

import io
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils import (
    load_data, preprocess, apply_pca,
    validate_data, detect_outliers_iqr,
    interpret_clusters, generate_text_report, generate_html_report,
)
from model import (
    plot_distributions, plot_gender_pie, plot_correlation_heatmap,
    plot_outlier_boxplots, plot_income_vs_spending,
    plot_elbow, compute_silhouette_scores, plot_silhouette_comparison,
    train_kmeans, load_model,
    plot_clusters_2d, plot_income_spending_clusters,
    plot_cluster_profiles, plot_dendrogram, run_hierarchical,
    predict_cluster, PALETTE,
)
from sklearn.metrics import silhouette_score


#  Page Config

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────── Custom CSS ──────────────────────────────────────

st.markdown("""
<style>
  /* ── Global ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
  }
  [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
  [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3 { color: #1d9e75 !important; }

  /* ── Metric cards ── */
  .metric-card {
    background: linear-gradient(135deg, #1a2332 0%, #1e2d42 100%);
    border: 1px solid #2a4060;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.8rem;
    transition: transform 0.2s, border-color 0.2s;
  }
  .metric-card:hover {
    transform: translateY(-2px);
    border-color: #1d9e75;
  }
  .metric-label { font-size: 12px; color: #8899aa; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 4px; }
  .metric-value { font-size: 28px; font-weight: 700; color: #1d9e75; }
  .metric-sub   { font-size: 12px; color: #667788; margin-top: 4px; }

  /* ── Cluster badge ── */
  .cluster-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 30px;
    font-size: 13px;
    font-weight: 600;
    margin: 4px;
    letter-spacing: 0.03em;
  }

  /* ── Section header ── */
  .section-header {
    font-size: 20px;
    font-weight: 700;
    color: #ffffff;
    border-left: 4px solid #1d9e75;
    padding-left: 12px;
    margin: 1.5rem 0 1rem;
  }

  /* ── Prediction result card ── */
  .predict-card {
    background: linear-gradient(135deg, #0d2b1d 0%, #0f3525 100%);
    border: 2px solid #1d9e75;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: fadeIn 0.5s ease-in-out;
  }
  .predict-emoji { font-size: 64px; }
  .predict-label { font-size: 26px; font-weight: 700; color: #1d9e75; margin: 12px 0 8px; }
  .predict-desc  { font-size: 14px; color: #8899aa; line-height: 1.6; }

  /* ── Animations ── */
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .fade-in { animation: fadeIn 0.4s ease-in-out; }

  /* ── Tab styling ── */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #0e1117;
    border-radius: 10px;
    padding: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
    color: #8899aa;
  }
  .stTabs [aria-selected="true"] {
    background: #1d9e75 !important;
    color: #ffffff !important;
  }

  /* ── Divider ── */
  hr { border-color: #1e2d42; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── Cache Helpers ───────────────────────────────────

@st.cache_data
def cached_load():
    return load_data()


@st.cache_resource
def cached_model():
    return load_model()


@st.cache_data
def cached_preprocess(df_hash):
    df = cached_load()
    return preprocess(df, features=["Age", "Annual_Income", "Spending_Score"])


# ─────────────────────────── Sidebar ─────────────────────────────────────────

with st.sidebar:
    st.markdown("##  Customer Segmentation")
    st.markdown("**ML-powered customer analysis using K-Means Clustering**")
    st.divider()

    page = st.radio(
        "Navigate",
        [" Overview", " EDA", " Model Training", " Clusters", " Predict", " Browse Data"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Model Info**")
    try:
        payload = cached_model()
        meta = payload["meta"]
        st.success(f" Model loaded  K = {meta['k']}")
        st.metric("Silhouette Score", f"{meta['silhouette']:.4f}")
        st.metric("Inertia",          f"{meta['inertia']:.1f}")
    except Exception as e:
        st.warning(" Run `python model.py` first")

    st.divider()
    st.markdown(
        "<small>Built with Scikit-learn · Streamlit<br>"
        "Dataset: Mall Customers (200 records)</small>",
        unsafe_allow_html=True,
    )


# ─────────────────────────── Load Data ───────────────────────────────────────

df = cached_load()
validation = validate_data(df)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ═════════════════════════════════════════════════════════════════════════════

if page == " Overview":
    st.markdown("#  Customer Segmentation Dashboard")
    st.markdown(
        "Automatically group customers into meaningful segments based on "
        "**Age**, **Annual Income**, and **Spending Score** using K-Means Clustering."
    )
    st.divider()

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
          <div class="metric-label">Total Customers</div>
          <div class="metric-value">{validation['rows']}</div>
          <div class="metric-sub">Mall Customers Dataset</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
          <div class="metric-label">Features Used</div>
          <div class="metric-value">3</div>
          <div class="metric-sub">Age · Income · Spending</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        try:
            k = cached_model()["meta"]["k"]
        except:
            k = "?"
        st.markdown(f"""<div class="metric-card">
          <div class="metric-label">Clusters (K)</div>
          <div class="metric-value">{k}</div>
          <div class="metric-sub">Optimal K via Elbow</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        try:
            sil = cached_model()["meta"]["silhouette"]
            sil_str = f"{sil:.4f}"
        except:
            sil_str = "?"
        st.markdown(f"""<div class="metric-card">
          <div class="metric-label">Silhouette Score</div>
          <div class="metric-value">{sil_str}</div>
          <div class="metric-sub">Cluster quality metric</div>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Dataset preview
    st.markdown('<div class="section-header"> Dataset Preview</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.dataframe(df.head(10), use_container_width=True)
    with col_r:
        st.markdown("**Data Quality Summary**")
        for label, val in [
            ("Rows",    validation["rows"]),
            ("Columns", validation["columns"]),
            ("Missing Values", validation["missing_total"]),
            ("Duplicates", validation["duplicates"]),
        ]:
            color = "#1d9e75" if val == 0 or label in ["Rows", "Columns"] else "#ef9f27"
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;
                        padding:8px 12px;margin-bottom:6px;
                        background:#1a2332;border-radius:8px;
                        border-left:3px solid {color}">
              <span style="color:#aaa;font-size:13px">{label}</span>
              <span style="color:{color};font-weight:600">{val}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("**Column Types**")
        for col, dtype in validation["dtypes"].items():
            st.markdown(f"`{col}` — `{dtype}`")

    st.divider()
    st.markdown("** How to Use This App**")
    cols = st.columns(4)
    steps = [
        ("", "EDA", "Explore distributions, correlations, and outliers"),
        ("", "Model Training", "Elbow method, Silhouette scores, K selection"),
        ("", "Clusters", "Visualise customer segments and profiles"),
        ("", "Predict", "Input a new customer and get their segment"),
    ]
    for c, (ico, title, desc) in zip(cols, steps):
        with c:
            st.markdown(f"""
            <div style="background:#1a2332;border-radius:10px;padding:1rem;
                        border:1px solid #2a4060;text-align:center;height:120px">
              <div style="font-size:28px">{ico}</div>
              <div style="color:#1d9e75;font-weight:600;margin:6px 0 4px">{title}</div>
              <div style="color:#778899;font-size:12px">{desc}</div>
            </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ═════════════════════════════════════════════════════════════════════════════

elif page == " EDA":
    st.markdown("#  Exploratory Data Analysis")
    st.markdown("Understand the dataset before modelling.")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Distributions", "Gender Split", "Correlation",
        "Outliers", "Income vs Spending",
    ])

    with tab1:
        st.markdown('<div class="section-header">Feature Distributions</div>',
                    unsafe_allow_html=True)
        st.markdown("Histograms + KDE curves for the three numeric features.")
        with st.spinner("Rendering…"):
            st.image(plot_distributions(df), use_column_width=True)
        st.info(" Age is roughly uniform (18–70). Income and Spending show multi-modal patterns — hinting at natural clusters.")

    with tab2:
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.markdown('<div class="section-header">Gender Distribution</div>',
                        unsafe_allow_html=True)
            with st.spinner("Rendering…"):
                st.image(plot_gender_pie(df), use_column_width=True)
        with col_right:
            st.markdown('<div class="section-header">Gender Breakdown</div>',
                        unsafe_allow_html=True)
            gender_counts = df["Gender"].value_counts()
            for g, cnt in gender_counts.items():
                pct = cnt / len(df) * 100
                color = "#ef9f27" if g == "Male" else "#378add"
                st.markdown(f"""
                <div style="margin:8px 0;padding:10px 14px;
                            background:#1a2332;border-radius:8px;
                            border-left:3px solid {color}">
                  <span style="color:#ccc">{g}</span>
                  <span style="float:right;color:{color};font-weight:600">{cnt} ({pct:.1f}%)</span>
                </div>""", unsafe_allow_html=True)
            st.info(" The dataset skews slightly female (~56%). Gender is encoded as a binary feature during preprocessing.")

    with tab3:
        st.markdown('<div class="section-header">Correlation Heatmap</div>',
                    unsafe_allow_html=True)
        st.markdown("Lower triangle shows Pearson correlations between numeric features.")
        with st.spinner("Rendering…"):
            st.image(plot_correlation_heatmap(df), use_column_width=True)
        corr_matrix = df[["Age", "Annual_Income", "Spending_Score"]].corr()
        st.markdown("**Correlation values:**")
        st.dataframe(corr_matrix.round(3), use_container_width=True)
        st.info(" Low correlation between features confirms they each contribute independent signal — ideal for clustering.")

    with tab4:
        st.markdown('<div class="section-header">Outlier Detection — IQR Boxplots</div>',
                    unsafe_allow_html=True)
        with st.spinner("Rendering…"):
            st.image(plot_outlier_boxplots(df), use_column_width=True)

        outlier_flags = detect_outliers_iqr(df, cols=["Age", "Annual_Income", "Spending_Score"])
        n_outliers = outlier_flags.any(axis=1).sum()
        st.markdown(f"**Outlier rows detected (IQR method): `{n_outliers}`**")
        if n_outliers > 0:
            st.dataframe(df[outlier_flags.any(axis=1)], use_container_width=True)
        else:
            st.success(" No significant outliers found.")

    with tab5:
        st.markdown('<div class="section-header">Annual Income vs Spending Score</div>',
                    unsafe_allow_html=True)
        with st.spinner("Rendering…"):
            st.image(plot_income_vs_spending(df), use_column_width=True)
        st.info(" Visual clusters are clearly visible even before K-Means — validating the clustering approach.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Training
# ═════════════════════════════════════════════════════════════════════════════

elif page == " Model Training":
    st.markdown("#  Model Training & Evaluation")

    try:
        payload = cached_model()
        X_scaled, scaler, feats = preprocess(df, features=["Age", "Annual_Income", "Spending_Score"])
        meta = payload["meta"]

        tab1, tab2, tab3, tab4 = st.tabs([
            "Elbow Method", "Silhouette Analysis",
            "Training Summary", "Hierarchical Comparison",
        ])

        with tab1:
            st.markdown('<div class="section-header">Elbow Method — Finding Optimal K</div>',
                        unsafe_allow_html=True)
            st.markdown("""
            The **Elbow Method** plots WCSS (Within-Cluster Sum of Squares) against K.
            The 'elbow' point — where the rate of decrease sharply changes — is the optimal K.
            """)
            with st.spinner("Computing elbow…"):
                st.image(plot_elbow(X_scaled), use_column_width=True)
            st.info(f" Optimal K selected: **{meta['k']}** (validated by Silhouette Score)")

        with tab2:
            st.markdown('<div class="section-header">Silhouette Score Analysis</div>',
                        unsafe_allow_html=True)
            st.markdown("""
            **Silhouette Score** ∈ [-1, 1] measures how similar each point is to its own cluster
            vs. other clusters. Higher is better (>0.5 = strong, >0.25 = reasonable).
            """)
            sil_scores = meta["sil_scores"]
            with st.spinner("Rendering…"):
                st.image(plot_silhouette_comparison(sil_scores), use_column_width=True)

            st.markdown("**Scores by K:**")
            for k, score in sorted(sil_scores.items()):
                bar_pct = int(score * 100 * 2)
                color = "#1d9e75" if k == meta["k"] else "#378add"
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">
                  <span style="color:#aaa;min-width:40px">K={k}</span>
                  <div style="flex:1;background:#1a2332;border-radius:4px;height:18px">
                    <div style="width:{bar_pct}%;background:{color};height:100%;border-radius:4px"></div>
                  </div>
                  <span style="color:{color};min-width:50px;font-weight:600">{score:.4f}</span>
                  {"" if k == meta['k'] else ""}
                </div>""", unsafe_allow_html=True)

        with tab3:
            st.markdown('<div class="section-header">Training Summary</div>',
                        unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Optimal K",       meta['k'])
            with col2:
                st.metric("Silhouette Score", f"{meta['silhouette']:.4f}")
            with col3:
                st.metric("Inertia",          f"{meta['inertia']:.2f}")

            st.markdown("**Algorithm Details:**")
            details = {
                "Algorithm":          "K-Means with k-means++ initialisation",
                "n_init":             "10 (best of 10 runs selected)",
                "max_iter":           "300",
                "Scaling":            "StandardScaler (zero mean, unit variance)",
                "Dimensionality":     "PCA to 2D for visualisation only",
                "Features":           ", ".join(feats),
            }
            for key, val in details.items():
                st.markdown(f"""
                <div style="display:flex;padding:8px 12px;margin-bottom:6px;
                            background:#1a2332;border-radius:8px">
                  <span style="color:#778899;min-width:160px">{key}</span>
                  <span style="color:#e0e0e0">{val}</span>
                </div>""", unsafe_allow_html=True)

        with tab4:
            st.markdown('<div class="section-header">Hierarchical Clustering Comparison</div>',
                        unsafe_allow_html=True)
            st.markdown("""
            **Agglomerative (Hierarchical) Clustering** builds a tree of clusters bottom-up.
            The **dendrogram** shows how clusters merge — cut at a height to get K groups.
            """)
            with st.spinner("Building dendrogram (first 50 rows)…"):
                st.image(plot_dendrogram(X_scaled, max_samples=50), use_column_width=True)

            hier_labels = run_hierarchical(X_scaled, k=meta["k"])
            hier_sil = silhouette_score(X_scaled, hier_labels)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("K-Means Silhouette",      f"{meta['silhouette']:.4f}", delta="baseline")
            with col2:
                delta = hier_sil - meta["silhouette"]
                st.metric("Hierarchical Silhouette", f"{hier_sil:.4f}", delta=f"{delta:+.4f}")

            if meta["silhouette"] >= hier_sil:
                st.success(" K-Means performs equally or better for this dataset.")
            else:
                st.info("ℹ Hierarchical Clustering scores slightly higher — consider using it.")

    except FileNotFoundError:
        st.error(" Model file not found. Run `python model.py` first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Clusters
# ═════════════════════════════════════════════════════════════════════════════

elif page == " Clusters":
    st.markdown("#  Cluster Visualisation & Insights")

    try:
        payload = cached_model()
        km     = payload["kmeans"]
        scaler = payload["scaler"]
        feats  = payload["features"]
        meta   = payload["meta"]
        cluster_info = meta["cluster_info"]

        X_scaled, _, _ = preprocess(df, features=feats, scaler=scaler, fit_scaler=False)
        labels = km.predict(X_scaled)
        df["Cluster"] = labels

        X_pca, pca, evr = apply_pca(X_scaled, n_components=2)
        centroids_pca = pca.transform(km.cluster_centers_)

        # ── Cluster Cards ──
        st.markdown('<div class="section-header">Segment Overview</div>',
                    unsafe_allow_html=True)

        cols = st.columns(min(len(cluster_info), 4))
        for i, (cid, info) in enumerate(cluster_info.items()):
            with cols[i % 4]:
                s = info["stats"]
                st.markdown(f"""
                <div style="background:#1a2332;border-radius:12px;padding:1rem;
                            border-left:4px solid {info['color']};margin-bottom:1rem">
                  <div style="font-size:26px">{info['emoji']}</div>
                  <div style="color:{info['color']};font-weight:600;font-size:13px;margin:4px 0">
                    Cluster {cid}
                  </div>
                  <div style="color:#e0e0e0;font-size:12px;font-weight:600;margin-bottom:8px">
                    {info['label']}
                  </div>
                  <div style="color:#778899;font-size:11px;line-height:1.5">
                     {s['count']} customers<br>
                     Avg Income: ${s['avg_income']}k<br>
                     Spending: {s['avg_spending']}/100<br>
                     Avg Age: {s['avg_age']}
                  </div>
                </div>""", unsafe_allow_html=True)

        st.divider()

        tab1, tab2, tab3 = st.tabs([
            "PCA 2D Plot", "Income vs Spending", "Cluster Profiles",
        ])

        with tab1:
            st.markdown(f"*PCA explains {evr.sum()*100:.1f}% of total variance*")
            with st.spinner("Rendering PCA scatter…"):
                st.image(
                    plot_clusters_2d(X_pca, labels, centroids_pca, cluster_info),
                    use_column_width=True,
                )

        with tab2:
            with st.spinner("Rendering…"):
                st.image(
                    plot_income_spending_clusters(df, labels, cluster_info),
                    use_column_width=True,
                )

        with tab3:
            with st.spinner("Rendering…"):
                st.image(plot_cluster_profiles(cluster_info), use_column_width=True)

        st.divider()

        # ── Business Insights ──
        st.markdown('<div class="section-header"> Business Insights & Strategy</div>',
                    unsafe_allow_html=True)
        for cid, info in cluster_info.items():
            with st.expander(f"{info['emoji']} Cluster {cid} — {info['label']}"):
                st.markdown(f"**Business Description:** {info['desc']}")
                s = info["stats"]
                col1, col2, col3 = st.columns(3)
                col1.metric("Avg Income",   f"${s['avg_income']}k")
                col2.metric("Avg Spending", f"{s['avg_spending']}/100")
                col3.metric("Avg Age",      f"{s['avg_age']} yrs")

        st.divider()

        # ── Download Reports ──
        st.markdown('<div class="section-header"> Download Reports</div>',
                    unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            txt = generate_text_report(cluster_info, meta)
            st.download_button(
                " Download Text Report",
                data=txt.encode("utf-8"),
                file_name="segmentation_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with col2:
            html_report = generate_html_report(cluster_info, meta)
            st.download_button(
                " Download HTML Report",
                data=html_report.encode("utf-8"),
                file_name="segmentation_report.html",
                mime="text/html",
                use_container_width=True,
            )

        st.divider()
        st.markdown('<div class="section-header"> Cluster Data Table</div>',
                    unsafe_allow_html=True)
        df_display = df.copy()
        df_display["Segment"] = df_display["Cluster"].map(
            {cid: f"{info['emoji']} {info['label']}" for cid, info in cluster_info.items()}
        )
        st.dataframe(df_display.drop(columns=["Cluster"]), use_container_width=True)

        csv = df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            " Download Segmented CSV",
            data=csv,
            file_name="customers_segmented.csv",
            mime="text/csv",
        )

    except FileNotFoundError:
        st.error(" Model not found. Run `python model.py` first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Predict
# ═════════════════════════════════════════════════════════════════════════════

elif page == " Predict":
    st.markdown("#  Predict Customer Segment")
    st.markdown("Enter a new customer's details to predict which segment they belong to.")

    try:
        payload = cached_model()
        meta = payload["meta"]
        cluster_info = meta["cluster_info"]

        col_form, col_result = st.columns([1, 1])

        with col_form:
            st.markdown('<div class="section-header">Customer Details</div>',
                        unsafe_allow_html=True)

            gender  = st.selectbox("Gender", ["Female", "Male"])
            age     = st.slider("Age",           min_value=18, max_value=80, value=35)
            income  = st.slider("Annual Income (k$)", min_value=10, max_value=140, value=60)
            spending = st.slider("Spending Score (1–100)", min_value=1, max_value=100, value=55)

            st.markdown("**Preview:**")
            st.markdown(f"""
            <div style="background:#1a2332;border-radius:10px;padding:1rem;
                        border:1px solid #2a4060;font-size:14px;color:#ccc">
               {gender} &nbsp;·&nbsp;  Age {age}
              &nbsp;·&nbsp;  ${income}k &nbsp;·&nbsp;  Score {spending}
            </div>""", unsafe_allow_html=True)

            predict_btn = st.button("Predict Segment", use_container_width=True,
                                    type="primary")

        with col_result:
            st.markdown('<div class="section-header">Prediction Result</div>',
                        unsafe_allow_html=True)

            if predict_btn:
                with st.spinner("Analysing customer…"):
                    result = predict_cluster(age, income, spending, gender)

                st.markdown(f"""
                <div class="predict-card fade-in">
                  <div class="predict-emoji">{result['emoji']}</div>
                  <div class="predict-label">{result['label']}</div>
                  <div style="color:#1d9e75;font-size:18px;margin-bottom:12px">
                    Cluster {result['cluster_id']}
                  </div>
                  <div class="predict-desc">{result['desc']}</div>
                </div>""", unsafe_allow_html=True)

                st.markdown("")
                st.markdown("** How this customer compares to cluster averages:**")
                cinfo = cluster_info.get(result["cluster_id"], {})
                if cinfo:
                    s = cinfo["stats"]
                    metrics = [
                        ("Annual Income",  income,   s["avg_income"],   "k$"),
                        ("Spending Score", spending, s["avg_spending"], "/100"),
                        ("Age",            age,      s["avg_age"],      " yrs"),
                    ]
                    for label, user_val, avg_val, unit in metrics:
                        diff = user_val - avg_val
                        color = "#1d9e75" if diff >= 0 else "#d85a30"
                        sign = "+" if diff >= 0 else ""
                        st.markdown(f"""
                        <div style="display:flex;justify-content:space-between;
                                    padding:8px 12px;margin-bottom:6px;
                                    background:#1a2332;border-radius:8px">
                          <span style="color:#aaa">{label}</span>
                          <span style="color:#e0e0e0">{user_val}{unit}</span>
                          <span style="color:{color}">{sign}{diff:.1f}{unit} vs avg</span>
                        </div>""", unsafe_allow_html=True)

                st.markdown("** Marketing Recommendation:**")
                recs = {
                    "High Income High Spender":  "Offer VIP membership, exclusive deals, and early access to premium products.",
                    "Low Income High Spender":   "Promote EMI schemes, buy-now-pay-later, and high-value bundle offers.",
                    "Average Customer":          "Enroll in loyalty programs and send personalised email campaigns.",
                    "Low Income Low Spender":    "Target with discount coupons, flash sales, and budget product lines.",
                    "High Income Low Spender":   "Focus on luxury brand storytelling and exclusive, limited-edition products.",
                }
                rec = recs.get(result["label"], "Develop personalised engagement strategy.")
                st.info(f" {rec}")

            else:
                st.markdown("""
                <div style="background:#1a2332;border-radius:12px;padding:2rem;
                            text-align:center;color:#778899;border:1px dashed #2a4060">
                  <div style="font-size:48px;margin-bottom:12px"></div>
                  <div>Adjust the sliders and click <b>Predict Segment</b></div>
                </div>""", unsafe_allow_html=True)

        st.divider()
        st.markdown('<div class="section-header"> All Segments Reference</div>',
                    unsafe_allow_html=True)
        cols = st.columns(len(cluster_info))
        for col, (cid, info) in zip(cols, cluster_info.items()):
            with col:
                s = info["stats"]
                st.markdown(f"""
                <div style="background:#1a2332;border-radius:10px;padding:0.8rem;
                            border-top:3px solid {info['color']};text-align:center;
                            font-size:12px">
                  <div style="font-size:22px">{info['emoji']}</div>
                  <div style="color:{info['color']};font-weight:600;margin:4px 0">
                    {info['label']}
                  </div>
                  <div style="color:#778899">
                    Income: ${s['avg_income']}k<br>
                    Spend: {s['avg_spending']}/100
                  </div>
                </div>""", unsafe_allow_html=True)

    except FileNotFoundError:
        st.error(" Model not found. Run `python model.py` first.")



# PAGE 6 — Browse Data


elif page == " Browse Data":
    st.markdown("#  Browse Data")
    st.markdown("Explore, filter, search, and export the customer dataset interactively.")
    st.divider()

    # ── Try to attach cluster labels if model is available ──
    try:
        payload = cached_model()
        km     = payload["kmeans"]
        scaler = payload["scaler"]
        feats  = payload["features"]
        meta   = payload["meta"]
        cluster_info = meta["cluster_info"]

        X_scaled, _, _ = preprocess(df, features=feats, scaler=scaler, fit_scaler=False)
        df_browse = df.copy()
        df_browse["Cluster"] = km.predict(X_scaled)
        df_browse["Segment"] = df_browse["Cluster"].map(
            {cid: f"{info['emoji']} {info['label']}" for cid, info in cluster_info.items()}
        )
        has_clusters = True
    except Exception:
        df_browse = df.copy()
        has_clusters = False

    # ── Sidebar Filters ──
    st.markdown('<div class="section-header"> Filters</div>', unsafe_allow_html=True)

    col_f1, col_f2, col_f3, col_f4 = st.columns(4)

    with col_f1:
        gender_filter = st.multiselect(
            "Gender",
            options=df_browse["Gender"].unique().tolist(),
            default=df_browse["Gender"].unique().tolist(),
        )

    with col_f2:
        age_min, age_max = int(df_browse["Age"].min()), int(df_browse["Age"].max())
        age_range = st.slider("Age Range", age_min, age_max, (age_min, age_max))

    with col_f3:
        inc_min, inc_max = float(df_browse["Annual_Income"].min()), float(df_browse["Annual_Income"].max())
        inc_range = st.slider("Annual Income (k$)", inc_min, inc_max, (inc_min, inc_max))

    with col_f4:
        spd_min, spd_max = float(df_browse["Spending_Score"].min()), float(df_browse["Spending_Score"].max())
        spd_range = st.slider("Spending Score", spd_min, spd_max, (spd_min, spd_max))

    # Segment filter (only if model is loaded)
    if has_clusters:
        all_segments = df_browse["Segment"].unique().tolist()
        seg_filter = st.multiselect(
            "Segment",
            options=all_segments,
            default=all_segments,
        )
    else:
        seg_filter = None

    # Search box
    search_query = st.text_input(" Search by Customer ID or any value", placeholder="e.g. 42 or Female")

    st.divider()

    # ── Apply Filters ──
    filtered = df_browse.copy()
    filtered = filtered[filtered["Gender"].isin(gender_filter)]
    filtered = filtered[(filtered["Age"] >= age_range[0]) & (filtered["Age"] <= age_range[1])]
    filtered = filtered[(filtered["Annual_Income"] >= inc_range[0]) & (filtered["Annual_Income"] <= inc_range[1])]
    filtered = filtered[(filtered["Spending_Score"] >= spd_range[0]) & (filtered["Spending_Score"] <= spd_range[1])]

    if has_clusters and seg_filter is not None:
        filtered = filtered[filtered["Segment"].isin(seg_filter)]

    if search_query.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(search_query.strip(), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    # ── Stats row ──
    total = len(df_browse)
    shown = len(filtered)
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    col_s1.markdown(f"""<div class="metric-card">
      <div class="metric-label">Total Rows</div>
      <div class="metric-value">{total}</div>
    </div>""", unsafe_allow_html=True)
    col_s2.markdown(f"""<div class="metric-card">
      <div class="metric-label">Filtered Rows</div>
      <div class="metric-value">{shown}</div>
    </div>""", unsafe_allow_html=True)
    col_s3.markdown(f"""<div class="metric-card">
      <div class="metric-label">Avg Income</div>
      <div class="metric-value">${filtered['Annual_Income'].mean():.1f}k</div>
    </div>""", unsafe_allow_html=True)
    col_s4.markdown(f"""<div class="metric-card">
      <div class="metric-label">Avg Spending</div>
      <div class="metric-value">{filtered['Spending_Score'].mean():.1f}</div>
    </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Column selector ──
    all_cols = filtered.columns.tolist()
    selected_cols = st.multiselect(
        "Select columns to display",
        options=all_cols,
        default=all_cols,
    )

    # ── Sort controls ──
    col_sort1, col_sort2 = st.columns([2, 1])
    with col_sort1:
        sort_col = st.selectbox("Sort by", options=selected_cols if selected_cols else all_cols)
    with col_sort2:
        sort_order = st.radio("Order", ["Ascending", "Descending"], horizontal=True)

    display_df = filtered[selected_cols].sort_values(
        by=sort_col,
        ascending=(sort_order == "Ascending"),
    ).reset_index(drop=True)

    # ── Data Table ──
    st.markdown(f'<div class="section-header"> Customer Records &nbsp;<span style="font-size:13px;color:#778899;font-weight:400">({shown} of {total} rows)</span></div>',
                unsafe_allow_html=True)

    if shown == 0:
        st.warning("No records match the current filters. Try adjusting the filters above.")
    else:
        st.dataframe(
            display_df,
            use_container_width=True,
            height=420,
        )

    st.divider()

    # ── Quick Summary stats ──
    st.markdown('<div class="section-header"> Quick Summary Statistics</div>', unsafe_allow_html=True)
    numeric_filtered = filtered.select_dtypes(include="number").drop(
        columns=[c for c in ["CustomerID", "Cluster"] if c in filtered.columns],
        errors="ignore",
    )
    st.dataframe(numeric_filtered.describe().round(2), use_container_width=True)

    st.divider()

    # ── Download section ──
    st.markdown('<div class="section-header"> Export Filtered Data</div>', unsafe_allow_html=True)
    col_d1, col_d2 = st.columns(2)

    with col_d1:
        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=" Download as CSV",
            data=csv_data,
            file_name=f"customers_filtered_{shown}_rows.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_d2:
        # Excel-compatible TSV as a simple alternative
        tsv_data = display_df.to_csv(index=False, sep="\t").encode("utf-8")
        st.download_button(
            label=" Download as TSV (Excel-compatible)",
            data=tsv_data,
            file_name=f"customers_filtered_{shown}_rows.tsv",
            mime="text/tab-separated-values",
            use_container_width=True,
        )

    if not has_clusters:
        st.info(" Tip: Run `python model.py` and reload to see Segment labels in the table.")
