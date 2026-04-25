#  Customer Segmentation using K-Means Clustering

> **ML-powered web app** that automatically groups customers into actionable business segments based on purchasing behavior.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

##  Problem Statement

Businesses accumulate large amounts of customer data but often lack tools to make sense of it. This project applies **unsupervised machine learning (K-Means Clustering)** to automatically segment customers into distinct groups based on:

- **Age**
- **Annual Income**
- **Spending Score**

These segments power targeted marketing, personalised offers, and strategic resource allocation.

---

##  Project Structure

```
customer_segmentation/
│
├── data/
│   ├── generate_data.py       # Script to create synthetic mall dataset
│   └── mall_customers.csv     # Generated dataset (200 customers)
│
├── models/
│   └── kmeans_model.pkl       # Saved trained model + scaler + metadata
│
├── reports/                   # Output folder for generated reports
│
├── utils.py                   # Shared helpers: preprocessing, report gen, IQR outliers
├── model.py                   # ML pipeline: EDA plots, Elbow, KMeans, Hierarchical
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

##  Installation & Setup

### 1. Clone / Download the project

```bash
git clone https://github.com/yourname/customer-segmentation.git
cd customer-segmentation
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the dataset

```bash
cd data
python generate_data.py
cd ..
```

### 5. Train the model

```bash
python model.py
```

This will:
- Load and preprocess the data
- Find optimal K using Elbow + Silhouette
- Train K-Means
- Save model to `models/kmeans_model.pkl`

### 6. Launch the web app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

##  Features

| Feature | Description |
|---------|-------------|
|  EDA Dashboard | Distributions, correlation heatmap, gender split, outlier detection |
|  Model Training | Elbow method, Silhouette analysis, training metrics |
|  Cluster Viz | PCA 2D scatter, Income vs Spending plot, cluster profiles |
|  Predictor | Real-time customer segment prediction with business recommendations |
|  Reports | Download HTML or text reports with full cluster analysis |
|  CSV Export | Download the full dataset with cluster labels appended |

---

##  ML Concepts Used

| Concept | Usage |
|---------|-------|
| K-Means Clustering | Primary segmentation algorithm |
| K-Means++ Init | Smarter centroid initialisation for faster convergence |
| Elbow Method | Select optimal K by minimising WCSS |
| Silhouette Score | Validate cluster quality (-1 to +1) |
| PCA | Dimensionality reduction to 2D for visualisation |
| StandardScaler | Feature scaling (zero mean, unit variance) |
| IQR Outlier Detection | Identify anomalous customers |
| Agglomerative Clustering | Comparison method using Ward linkage |
| Pickle | Model serialisation and persistence |

---

##  Customer Segments

| Segment | Emoji | Description |
|---------|-------|-------------|
| High Income High Spender |  | Premium customers — VIP retention targets |
| Low Income High Spender |  | Impulse buyers — promote EMI and bundles |
| Average Customer | | Consistent behavior — loyalty programs |
| Low Income Low Spender |  | Budget-conscious — discount campaigns |
| High Income Low Spender | | Conservative wealthy — premium positioning |

---

##  Screenshots

> Add screenshots of your running app here after deployment:
> - Overview Dashboard
> - EDA tab (distributions, heatmap)
> - Cluster PCA scatter
> - Prediction page

---

##  Deployment

### Deploy to Streamlit Cloud (Free)

1. Push your project to GitHub (include `requirements.txt`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect GitHub repo → select `app.py` → Deploy

>  Make sure `mall_customers.csv` and `kmeans_model.pkl` are committed, OR add a step in `app.py` to auto-train if the model doesn't exist.

---

##  Real-World Applications

- **E-commerce**: Personalise product recommendations per segment
- **Banking**: Target credit card offers by spending behavior
- **Healthcare**: Group patients by treatment adherence patterns
- **Retail**: Optimise shelf layouts and promotions by customer type
- **Telecom**: Churn prediction by usage and payment segment

---

##  Improvements & Next Steps

- [ ] Add more features: purchase frequency, recency (RFM analysis)
- [ ] Try DBSCAN for non-spherical clusters
- [ ] Add Gaussian Mixture Models (soft clustering)
- [ ] Connect to a real database (PostgreSQL / BigQuery)
- [ ] Deploy on AWS EC2 or Render.com
- [ ] Add authentication layer with Streamlit-Authenticator

---

##  Interview Questions

Based on this project, be ready for:

1. **Why K-Means and not DBSCAN?** — K-Means is fast and interpretable; DBSCAN handles arbitrary shapes but requires density parameter tuning.
2. **What is the Elbow Method?** — Plot WCSS vs K; the 'elbow' indicates diminishing returns from adding more clusters.
3. **What does Silhouette Score measure?** — Cohesion (within-cluster distance) vs. separation (between-cluster distance). Range: -1 to +1.
4. **Why use PCA for visualisation?** — Projects high-dimensional data to 2D by preserving maximum variance directions.
5. **How does K-Means++ differ from K-Means?** — Smarter initialisation: each new centroid is chosen with probability proportional to distance from existing centroids.
6. **What are limitations of K-Means?** — Assumes spherical clusters, sensitive to outliers, requires K upfront.
7. **How would you handle categorical features like Gender?** — Binary encode (0/1) or use Gower distance for mixed data.
8. **Why StandardScaler before clustering?** — K-Means uses Euclidean distance; unscaled features with larger ranges dominate the distance calculation.

---

##  Author

**Kirtan** — BCA  Pre Final Year | AI & ML Specialisation  
Baba Farid College of Engineering and Technology, Punjab

---

##  License

MIT License — free to use for academic and commercial purposes.

# Customer-Segmentation-using-K-Means-
