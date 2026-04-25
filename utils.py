

import io
import os
import textwrap
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ─────────────────────────── Data Loading ────────────────────────────────────

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "mall_customers.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    
    df = pd.read_csv(path)
    return df


def validate_data(df: pd.DataFrame) -> dict:
    
    return {
        "rows":          len(df),
        "columns":       len(df.columns),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicates":    int(df.duplicated().sum()),
        "dtypes":        df.dtypes.astype(str).to_dict(),
    }


# ─────────────────────────── Preprocessing ───────────────────────────────────

def preprocess(df: pd.DataFrame,
               features: list = None,
               scaler: StandardScaler = None,
               fit_scaler: bool = True):
    
    df = df.copy()

  
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

   
    if "Gender" in df.columns:
        df["Gender_Enc"] = (df["Gender"] == "Male").astype(int)

  
    if features is None:
        features = ["Age", "Annual_Income", "Spending_Score"]

   
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Features not found in DataFrame: {missing}")

    X = df[features].values

    # Scale
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, scaler, features


def detect_outliers_iqr(df: pd.DataFrame,
                        cols: list = None) -> pd.DataFrame:
   
    if cols is None:
        cols = df.select_dtypes(include=np.number).columns.tolist()

    outlier_mask = pd.DataFrame(False, index=df.index, columns=cols)
    for col in cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        outlier_mask[col] = (df[col] < lo) | (df[col] > hi)

    return outlier_mask


# ─────────────────────────── PCA ─────────────────────────────────────────────

def apply_pca(X_scaled: np.ndarray, n_components: int = 2):
    
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca, pca.explained_variance_ratio_


# ─────────────────────────── Cluster Interpretation ──────────────────────────

CLUSTER_LABELS = {
    # Assigned after fitting; keys are flexible — see model.py interpret_clusters()
    "High Income High Spender":    {"emoji": "", "color": "#1d9e75", "desc": "Premium customers. High purchase value and frequency. Priority retention targets."},
    "Low Income High Spender":     {"emoji": "", "color": "#ef9f27", "desc": "Impulse buyers. Spend beyond income. Respond well to EMI and promotional offers."},
    "Average Customer":            {"emoji": "", "color": "#378add", "desc": "Middle-of-the-road. Consistent, predictable behavior. Good for loyalty programs."},
    "Low Income Low Spender":      {"emoji": "", "color": "#d85a30", "desc": "Budget-conscious. Price-sensitive. Attract with discount campaigns."},
    "High Income Low Spender":     {"emoji": "", "color": "#7f77dd", "desc": "Wealthy but conservative. High potential. Need premium brand positioning."},
}


def interpret_clusters(df_with_labels: pd.DataFrame,
                       label_col: str = "Cluster") -> dict:
    
    clusters = {}
    grouped = df_with_labels.groupby(label_col)

    for cid, grp in grouped:
        stats = {
            "count":          len(grp),
            "avg_income":     round(grp["Annual_Income"].mean(), 1),
            "avg_spending":   round(grp["Spending_Score"].mean(), 1),
            "avg_age":        round(grp["Age"].mean(), 1),
            "pct_female":     round((grp["Gender"] == "Female").mean() * 100, 1),
        }

        # Rule-based label assignment
        inc = stats["avg_income"]
        spd = stats["avg_spending"]

        if inc >= 60 and spd >= 60:
            key = "High Income High Spender"
        elif inc < 45 and spd >= 60:
            key = "Low Income High Spender"
        elif inc >= 60 and spd < 40:
            key = "High Income Low Spender"
        elif inc < 45 and spd < 40:
            key = "Low Income Low Spender"
        else:
            key = "Average Customer"

        meta = CLUSTER_LABELS[key]
        clusters[cid] = {"label": key, "stats": stats, **meta}

    return clusters


# ─────────────────────────── Report Generation ───────────────────────────────

def generate_text_report(cluster_info: dict,
                         model_meta: dict) -> str:
   
    lines = [
        "=" * 64,
        "  CUSTOMER SEGMENTATION REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 64,
        "",
        f"  Model      : K-Means Clustering",
        f"  Clusters   : {model_meta.get('k', '?')}",
        f"  Inertia    : {model_meta.get('inertia', 0):.2f}",
        f"  Silhouette : {model_meta.get('silhouette', 0):.4f}",
        "",
        "-" * 64,
        "  CLUSTER BREAKDOWN",
        "-" * 64,
    ]

    for cid, info in cluster_info.items():
        s = info["stats"]
        lines += [
            "",
            f"  Cluster {cid} — {info['emoji']}  {info['label']}",
            f"  {info['desc']}",
            "",
            f"    Customers    : {s['count']}",
            f"    Avg Income   : ${s['avg_income']}k",
            f"    Avg Spending : {s['avg_spending']}/100",
            f"    Avg Age      : {s['avg_age']} yrs",
            f"    % Female     : {s['pct_female']}%",
        ]

    lines += ["", "=" * 64]
    return "\n".join(lines)


def generate_html_report(cluster_info: dict, model_meta: dict) -> str:
    
    rows = ""
    for cid, info in cluster_info.items():
        s = info["stats"]
        rows += f"""
        <tr>
          <td><b>{info['emoji']} {info['label']}</b></td>
          <td>{s['count']}</td>
          <td>${s['avg_income']}k</td>
          <td>{s['avg_spending']}/100</td>
          <td>{s['avg_age']} yrs</td>
          <td>{s['pct_female']}%</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Customer Segmentation Report</title>
<style>
  body {{ font-family: Arial, sans-serif; padding: 2rem; color: #222; }}
  h1 {{ color: #1d9e75; }} h2 {{ color: #378add; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
  th {{ background: #1d9e75; color: #fff; padding: 10px; text-align: left; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #eee; }}
  tr:nth-child(even) {{ background: #f7f7f7; }}
  .meta {{ display: flex; gap: 2rem; margin: 1rem 0; }}
  .card {{ background: #f0f9f5; border-left: 4px solid #1d9e75; padding: 1rem; border-radius: 6px; }}
</style></head><body>
<h1>Customer Segmentation Report</h1>
<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<div class="meta">
  <div class="card"><b>Algorithm</b><br>K-Means Clustering</div>
  <div class="card"><b>Clusters (K)</b><br>{model_meta.get('k','?')}</div>
  <div class="card"><b>Silhouette Score</b><br>{model_meta.get('silhouette',0):.4f}</div>
  <div class="card"><b>Inertia</b><br>{model_meta.get('inertia',0):.2f}</div>
</div>
<h2>Cluster Breakdown</h2>
<table>
  <tr><th>Segment</th><th>Count</th><th>Avg Income</th><th>Avg Spending</th><th>Avg Age</th><th>% Female</th></tr>
  {rows}
</table>
</body></html>"""
