

import os
import io
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # Non-interactive backend (for server / Streamlit)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

from utils import (
    load_data, preprocess, apply_pca,
    detect_outliers_iqr, interpret_clusters
)

# ─────────────────────── Paths ───────────────────────────────────────────────

MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "kmeans_model.pkl")
META_PATH  = os.path.join(MODEL_DIR, "model_meta.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────── Color palette ───────────────────────────────────────

PALETTE = ["#1d9e75", "#ef9f27", "#378add", "#d85a30", "#7f77dd",
           "#e24b4a", "#9FE1CB", "#FAC775", "#85B7EB"]


# ═════════════════════════════════════════════════════════════════════════════
# EDA Visualizations


def fig_to_bytes(fig) -> bytes:
   
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    plt.close(fig)
    return buf.read()


def plot_distributions(df: pd.DataFrame) -> bytes:
    """Histogram + KDE for Age, Annual_Income, Spending_Score."""
    numeric_cols = ["Age", "Annual_Income", "Spending_Score"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor("#0e1117")

    for ax, col, color in zip(axes, numeric_cols, PALETTE):
        ax.set_facecolor("#1a1d24")
        sns.histplot(df[col], kde=True, color=color, ax=ax,
                     edgecolor="none", alpha=0.85)
        ax.set_title(col, color="#e0e0e0", fontsize=13, pad=10)
        ax.tick_params(colors="#888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.set_xlabel("")
        ax.set_ylabel("Count", color="#888", fontsize=10)

    fig.suptitle("Feature Distributions", color="#ffffff", fontsize=15, y=1.02)
    fig.tight_layout()
    return fig_to_bytes(fig)


def plot_gender_pie(df: pd.DataFrame) -> bytes:
    """Pie chart of gender split."""
    counts = df["Gender"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index,
        autopct="%1.1f%%",
        colors=["#378add", "#ef9f27"],
        startangle=140,
        wedgeprops={"edgecolor": "#0e1117", "linewidth": 2},
    )
    for t in texts:
        t.set_color("#cccccc")
        t.set_fontsize(12)
    for at in autotexts:
        at.set_color("#0e1117")
        at.set_fontsize(11)
        at.set_fontweight("bold")
    ax.set_title("Gender Distribution", color="#ffffff", fontsize=14, pad=15)
    return fig_to_bytes(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> bytes:
    """Correlation matrix heatmap for numeric features."""
    numeric = df[["Age", "Annual_Income", "Spending_Score"]].copy()
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    mask = np.triu(np.ones_like(corr, dtype=bool))   # Only lower triangle
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0,
        linewidths=0.5, linecolor="#333",
        ax=ax, cbar_kws={"shrink": 0.8},
        annot_kws={"size": 12, "weight": "bold"},
        vmin=-1, vmax=1,
    )
    ax.set_title("Correlation Heatmap", color="#ffffff", fontsize=14, pad=12)
    ax.tick_params(colors="#aaa", labelsize=11)
    plt.xticks(rotation=30)
    plt.yticks(rotation=0)
    fig.tight_layout()
    return fig_to_bytes(fig)


def plot_outlier_boxplots(df: pd.DataFrame) -> bytes:
    """Boxplots to visualise potential outliers per numeric feature."""
    cols = ["Age", "Annual_Income", "Spending_Score"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.patch.set_facecolor("#0e1117")

    for ax, col, color in zip(axes, cols, PALETTE):
        ax.set_facecolor("#1a1d24")
        bp = ax.boxplot(df[col].dropna(), patch_artist=True,
                        medianprops={"color": "#ffffff", "linewidth": 2},
                        flierprops={"marker": "o", "color": color, "alpha": 0.6,
                                    "markersize": 5})
        bp["boxes"][0].set_facecolor(color)
        bp["boxes"][0].set_alpha(0.75)
        ax.set_title(col, color="#e0e0e0", fontsize=13, pad=8)
        ax.tick_params(colors="#888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    fig.suptitle("Outlier Detection — IQR Boxplots", color="#ffffff",
                 fontsize=15, y=1.02)
    fig.tight_layout()
    return fig_to_bytes(fig)


def plot_income_vs_spending(df: pd.DataFrame) -> bytes:
    """Scatter of Annual Income vs Spending Score, colored by Gender."""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    for gender, color in zip(["Female", "Male"], ["#ef9f27", "#378add"]):
        subset = df[df["Gender"] == gender]
        ax.scatter(subset["Annual_Income"], subset["Spending_Score"],
                   c=color, label=gender, alpha=0.75, s=60, edgecolors="none")

    ax.set_xlabel("Annual Income (k$)", color="#aaa", fontsize=11)
    ax.set_ylabel("Spending Score (1-100)", color="#aaa", fontsize=11)
    ax.set_title("Income vs Spending Score", color="#fff", fontsize=14, pad=12)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.legend(facecolor="#1a1d24", labelcolor="#ccc", fontsize=11)
    fig.tight_layout()
    return fig_to_bytes(fig)


# ═════════════════════════════════════════════════════════════════════════════
# Elbow Method & Silhouette
# ═════════════════════════════════════════════════════════════════════════════

def plot_elbow(X_scaled: np.ndarray,
               k_range: range = range(2, 11)) -> bytes:
  
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10,
                    max_iter=300, random_state=42)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    ax.plot(list(k_range), inertias, "o-",
            color="#1d9e75", linewidth=2.5, markersize=8,
            markerfacecolor="#ef9f27", markeredgecolor="none")

    # Annotate elbow (rough heuristic: biggest second-derivative)
    diffs2 = np.diff(np.diff(inertias))
    elbow_k = list(k_range)[np.argmax(diffs2) + 1]
    ax.axvline(x=elbow_k, color="#ef9f27", linestyle="--",
               linewidth=1.5, alpha=0.8, label=f"Optimal K = {elbow_k}")

    ax.set_xlabel("Number of Clusters (K)", color="#aaa", fontsize=12)
    ax.set_ylabel("WCSS (Inertia)", color="#aaa", fontsize=12)
    ax.set_title("Elbow Method — Optimal K Selection", color="#fff",
                 fontsize=14, pad=12)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.legend(facecolor="#1a1d24", labelcolor="#ccc", fontsize=11)
    ax.set_xticks(list(k_range))
    fig.tight_layout()
    return fig_to_bytes(fig)


def compute_silhouette_scores(X_scaled: np.ndarray,
                               k_range: range = range(2, 9)) -> dict:
    
    return {
        k: silhouette_score(
            X_scaled,
            KMeans(n_clusters=k, init="k-means++", n_init=10,
                   random_state=42).fit_predict(X_scaled)
        )
        for k in k_range
    }


def plot_silhouette_comparison(scores: dict) -> bytes:
  
    ks = list(scores.keys())
    vals = list(scores.values())
    best_k = max(scores, key=scores.get)

    colors = ["#1d9e75" if k == best_k else "#378add" for k in ks]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    bars = ax.bar(ks, vals, color=colors, edgecolor="none", width=0.6)
    ax.bar_label(bars, fmt="%.3f", color="#ccc", fontsize=10, padding=4)

    ax.set_xlabel("Number of Clusters (K)", color="#aaa", fontsize=12)
    ax.set_ylabel("Silhouette Score", color="#aaa", fontsize=12)
    ax.set_title("Silhouette Score vs K", color="#fff", fontsize=14, pad=12)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.set_xticks(ks)

    patch = mpatches.Patch(color="#1d9e75", label=f"Best K = {best_k}")
    ax.legend(handles=[patch], facecolor="#1a1d24", labelcolor="#ccc", fontsize=11)
    fig.tight_layout()
    return fig_to_bytes(fig)


# ═════════════════════════════════════════════════════════════════════════════
# K-Means Training & Saving
# ═════════════════════════════════════════════════════════════════════════════

def train_kmeans(X_scaled: np.ndarray,
                 k: int = 5) -> KMeans:
   
    km = KMeans(
        n_clusters=k,
        init="k-means++",   
        n_init=10,           
        max_iter=300,
        random_state=42,
    )
    km.fit(X_scaled)
    return km


def save_model(km: KMeans, scaler, features: list, meta: dict):
    """Pickle the trained model, scaler, and metadata to disk."""
    payload = {
        "kmeans":   km,
        "scaler":   scaler,
        "features": features,
        "meta":     meta,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(f"Model saved → {MODEL_PATH}")


def load_model() -> dict:
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python model.py first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ═════════════════════════════════════════════════════════════════════════════
# Cluster Visualizations
# ═════════════════════════════════════════════════════════════════════════════

def plot_clusters_2d(X_pca: np.ndarray,
                     labels: np.ndarray,
                     centroids_pca: np.ndarray,
                     cluster_info: dict) -> bytes:
    """
    2D scatter of PCA-reduced data, color-coded by cluster.
    Centroids are marked with a star.
    """
    k = len(np.unique(labels))
    colors = PALETTE[:k]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    for cid in range(k):
        mask = labels == cid
        info = cluster_info.get(cid, {})
        label = info.get("label", f"Cluster {cid}")
        emoji = info.get("emoji", "")
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=colors[cid], label=f"{emoji} {label}",
            alpha=0.75, s=65, edgecolors="none",
        )

    # Centroids
    ax.scatter(
        centroids_pca[:, 0], centroids_pca[:, 1],
        marker="*", s=300, c="#ffffff", edgecolors="#000", linewidths=0.8,
        zorder=5, label="Centroids",
    )

    ax.set_xlabel("Principal Component 1", color="#aaa", fontsize=11)
    ax.set_ylabel("Principal Component 2", color="#aaa", fontsize=11)
    ax.set_title("Customer Segments — PCA Projection", color="#fff",
                 fontsize=14, pad=12)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.legend(facecolor="#1a1d24", labelcolor="#ccc", fontsize=10,
              loc="upper right", markerscale=1.2)
    fig.tight_layout()
    return fig_to_bytes(fig)


def plot_income_spending_clusters(df: pd.DataFrame,
                                   labels: np.ndarray,
                                   cluster_info: dict) -> bytes:
    """Classic Income vs Spending scatter, colored by K-Means clusters."""
    k = len(np.unique(labels))
    colors = PALETTE[:k]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    for cid in range(k):
        mask = labels == cid
        info = cluster_info.get(cid, {})
        label = info.get("label", f"Cluster {cid}")
        emoji = info.get("emoji", "")
        ax.scatter(
            df.loc[mask, "Annual_Income"],
            df.loc[mask, "Spending_Score"],
            c=colors[cid], label=f"{emoji} {label}",
            alpha=0.8, s=70, edgecolors="none",
        )

    ax.set_xlabel("Annual Income (k$)", color="#aaa", fontsize=11)
    ax.set_ylabel("Spending Score (1-100)", color="#aaa", fontsize=11)
    ax.set_title("Clusters — Income vs Spending Score", color="#fff",
                 fontsize=14, pad=12)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.legend(facecolor="#1a1d24", labelcolor="#ccc", fontsize=10)
    fig.tight_layout()
    return fig_to_bytes(fig)


def plot_cluster_profiles(cluster_info: dict) -> bytes:
    """Radar-style grouped bar chart showing avg stats per cluster."""
    cids   = list(cluster_info.keys())
    labels = [cluster_info[c]["label"] for c in cids]
    inc    = [cluster_info[c]["stats"]["avg_income"]   for c in cids]
    spd    = [cluster_info[c]["stats"]["avg_spending"] for c in cids]
    age    = [cluster_info[c]["stats"]["avg_age"]      for c in cids]

    x = np.arange(len(cids))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    ax.bar(x - width, inc, width, label="Avg Income (k$)", color="#1d9e75", alpha=0.85)
    ax.bar(x,         spd, width, label="Spending Score",  color="#ef9f27", alpha=0.85)
    ax.bar(x + width, age, width, label="Avg Age",         color="#378add", alpha=0.85)

    ax.set_xticks(x)
    short_labels = [l.replace(" ", "\n") for l in labels]
    ax.set_xticklabels(short_labels, color="#ccc", fontsize=9)
    ax.set_title("Cluster Profiles — Key Metrics", color="#fff",
                 fontsize=14, pad=12)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.legend(facecolor="#1a1d24", labelcolor="#ccc", fontsize=11)
    fig.tight_layout()
    return fig_to_bytes(fig)


# ═════════════════════════════════════════════════════════════════════════════
# Hierarchical Clustering (Comparison)
# ═════════════════════════════════════════════════════════════════════════════

def plot_dendrogram(X_scaled: np.ndarray,
                    max_samples: int = 50) -> bytes:
    """
    Ward linkage dendrogram.
    Hierarchical Clustering alternative to K-Means.
    Only uses max_samples rows for readability.
    """
    sample = X_scaled[:max_samples]
    Z = linkage(sample, method="ward")

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d24")

    dendrogram(
        Z, ax=ax,
        color_threshold=0,
        above_threshold_color="#1d9e75",
        link_color_func=lambda k: "#1d9e75",
        leaf_font_size=8,
    )
    ax.set_title("Hierarchical Clustering — Ward Dendrogram",
                 color="#fff", fontsize=14, pad=12)
    ax.set_xlabel("Sample Index", color="#aaa", fontsize=11)
    ax.set_ylabel("Distance", color="#aaa", fontsize=11)
    ax.tick_params(colors="#888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    fig.tight_layout()
    return fig_to_bytes(fig)


def run_hierarchical(X_scaled: np.ndarray, k: int = 5) -> np.ndarray:
    """Return cluster labels from Agglomerative (Hierarchical) Clustering."""
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
    return hc.fit_predict(X_scaled)


# ═════════════════════════════════════════════════════════════════════════════
# Prediction (Single Customer)
# ═════════════════════════════════════════════════════════════════════════════

def predict_cluster(age: float, income: float, spending: float,
                    gender: str = "Female") -> dict:
   
    payload = load_model()
    km: KMeans        = payload["kmeans"]
    scaler            = payload["scaler"]
    features: list    = payload["features"]
    meta: dict        = payload["meta"]
    cluster_info: dict = meta.get("cluster_info", {})

    # Build input row matching training features
    row = {"Age": age, "Annual_Income": income, "Spending_Score": spending}
    X_new = np.array([[row[f] for f in features]])
    X_scaled_new = scaler.transform(X_new)

    cid = int(km.predict(X_scaled_new)[0])
    info = cluster_info.get(cid, {"label": f"Cluster {cid}", "emoji": "❓",
                                   "color": "#888", "desc": ""})
    return {"cluster_id": cid, **info}


# ═════════════════════════════════════════════════════════════════════════════
# Main — Train and Save
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  Customer Segmentation — Model Training")
    print("=" * 55)

    # 1. Load data
    df = load_data()
    print(f"\n[1] Data loaded: {df.shape}")

    # 2. Preprocess
    FEATURES = ["Age", "Annual_Income", "Spending_Score"]
    X_scaled, scaler, feature_names = preprocess(df, features=FEATURES)
    print(f"[2] Preprocessing done. Features: {feature_names}")

    # 3. Optimal K via Elbow + Silhouette
    sil_scores = compute_silhouette_scores(X_scaled)
    best_k = max(sil_scores, key=sil_scores.get)
    print(f"[3] Best K by Silhouette: {best_k}  (score={sil_scores[best_k]:.4f})")

    # 4. Train
    km = train_kmeans(X_scaled, k=best_k)
    labels = km.labels_
    inertia = km.inertia_
    sil = silhouette_score(X_scaled, labels)
    print(f"[4] K-Means trained  |  Inertia: {inertia:.2f}  |  Silhouette: {sil:.4f}")

    # 5. PCA for visualizations
    X_pca, pca, evr = apply_pca(X_scaled, n_components=2)
    centroids_pca = pca.transform(km.cluster_centers_)
    print(f"[5] PCA done  |  Explained variance: {evr.sum()*100:.1f}%")

    # 6. Cluster interpretation
    df["Cluster"] = labels
    cluster_info = interpret_clusters(df, label_col="Cluster")
    print("[6] Cluster labels:")
    for cid, info in cluster_info.items():
        s = info["stats"]
        print(f"    Cluster {cid}: {info['emoji']} {info['label']}  "
              f"(n={s['count']}, income={s['avg_income']}, spend={s['avg_spending']})")

    # 7. Save model
    meta = {
        "k":            best_k,
        "inertia":      inertia,
        "silhouette":   sil,
        "sil_scores":   sil_scores,
        "cluster_info": cluster_info,
        "pca_evr":      evr,
    }
    save_model(km, scaler, feature_names, meta)

    print("\n[✓] All done. Run: streamlit run app.py")
