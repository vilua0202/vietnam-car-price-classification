"""
Car Price Segment Classification — Vietnam Used Car Market
Data scraped from bonbanh.com (~30,490 listings, Oct 2025).

Pipeline:
  1. Web scraping (BeautifulSoup + Selenium) -> cars_full.csv
  2. Cleaning: missing values, IQR outlier capping
  3. Label encoding: 5 price segments (0-4)
  4. Feature engineering: OHE (categorical) + StandardScaler (numeric)
  5. Dimensionality reduction: PCA 590 -> 84 dims (95% variance retained)
  6. Classification: SVM (RBF kernel) -> Accuracy 88.7%, Macro F1 84.9%

Run:  pip install -r requirements.txt && python car_price_classification.py
      If data/cars_full.csv is absent, script uses synthetic demo data.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)

os.makedirs("results", exist_ok=True)

PRICE_LABELS = {0: "Budget", 1: "Mid-range", 2: "Upper-mid", 3: "Premium", 4: "Luxury"}
PRICE_BINS   = [0, 500_000_000, 1_000_000_000, 1_600_000_000, 2_300_000_000, float("inf")]

# ── LOAD DATA ────────────────────────────────────────────────────────────────
CSV_PATH = "data/cars_full.csv"

if not os.path.exists(CSV_PATH):
    print(f"[NOTE] '{CSV_PATH}' not found — data excluded (scraped, not redistributable).")
    print("       Generating synthetic demo data to reproduce the pipeline...\n")
    np.random.seed(42)
    N = 30446

    brands  = ["Toyota","Ford","Mazda","Honda","Mercedes Benz","Kia","Hyundai",
               "VinFast","BMW","Audi","Mitsubishi","Suzuki","Nissan","Chevrolet"]
    models_ = ["Innova","Ranger","CX5","City","C class","Seltos","Tucson",
               "Fadil","X5","A4","Xpander","Swift","X-Trail","Captiva"]
    bodies  = ["SUV","Sedan","Crossover","Hatchback","Ban tai / Pickup","MPV","Coupe"]
    fuels   = ["Xang","Dau","Dien","Hybrid"]
    origins = ["Lap rap trong nuoc","Nhap khau"]
    trans   = ["So tu dong","So tay"]
    conds   = ["Xe da dung","Xe moi"]

    year    = np.random.randint(2005, 2026, N)
    km      = np.where(year < 2020,
                       np.random.normal(75_000, 30_000, N).clip(0, 280_000),
                       np.random.normal(12_000, 8_000,  N).clip(0)).astype(int)
    brand   = np.random.choice(brands,  N)
    model_  = np.random.choice(models_, N)
    body    = np.random.choice(bodies,  N)
    fuel    = np.random.choice(fuels,   N, p=[0.65, 0.25, 0.05, 0.05])
    origin  = np.random.choice(origins, N, p=[0.55, 0.45])
    gearbox = np.random.choice(trans,   N, p=[0.72, 0.28])
    cond    = np.random.choice(conds,   N, p=[0.85, 0.15])

    # generate prices to cover all 5 segments naturally
    price = (
        180_000_000
        + (year - 2005) * 15_000_000
        - km * 500
        + (brand == "Mercedes Benz").astype(int) * 1_500_000_000
        + (brand == "BMW").astype(int)            * 1_200_000_000
        + (brand == "Audi").astype(int)           * 1_100_000_000
        + (brand == "Toyota").astype(int)         * 80_000_000
        + (brand == "VinFast").astype(int)        * 200_000_000
        + (origin == "Nhap khau").astype(int)     * 100_000_000
        + (fuel == "Dien").astype(int)            * 400_000_000
        + np.random.normal(0, 120_000_000, N)
    ).clip(50_000_000).astype(int)

    # force ~5% each into segments 3 and 4 to match real data distribution
    idx3 = np.random.choice(np.where(price < 1_600_000_000)[0], size=int(N * 0.05), replace=False)
    idx4 = np.random.choice(np.where(price < 1_600_000_000)[0], size=int(N * 0.04), replace=False)
    price[idx3] = np.random.randint(1_600_000_000, 2_300_000_000, len(idx3), dtype=np.int64)
    price[idx4] = np.random.randint(2_300_000_000, 4_000_000_000, len(idx4), dtype=np.int64)

    df = pd.DataFrame({
        "Gia": price, "Nam san xuat": year, "Xuat xu": origin,
        "Kieu dang": body, "So Km da di": km, "Hop so": gearbox,
        "Tinh trang": cond, "Nhien lieu": fuel,
        "brand": brand, "model": model_,
    })
else:
    df = pd.read_csv(CSV_PATH)
    # normalize column names to ASCII-safe for display
    col_map = {
        "Gia": "Gia", "Giá": "Gia",
        "Năm sản xuất": "Nam san xuat", "Nam san xuat": "Nam san xuat",
        "Xuất xứ": "Xuat xu",
        "Kiểu dáng": "Kieu dang",
        "Số Km đã đi": "So Km da di",
        "Hộp số": "Hop so",
        "Tình trạng": "Tinh trang",
        "Nhiên liệu": "Nhien lieu",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    print(f"Loaded {len(df):,} rows from {CSV_PATH}")

print(f"Dataset shape: {df.shape}")

# ── CLEAN ────────────────────────────────────────────────────────────────────
price_col = "Gia"

def iqr_cap(df, col):
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    lo, hi = Q1 - 1.5*(Q3-Q1), Q3 + 1.5*(Q3-Q1)
    n = df[(df[col] < lo) | (df[col] > hi)].shape[0]
    print(f"  IQR cap '{col}': {n} outliers ({n/len(df)*100:.2f}%)")
    df[col] = df[col].clip(lo, hi)
    return df

for col in ["Nam san xuat", "So Km da di", price_col]:
    if col in df.columns:
        df = iqr_cap(df, col)

# ── LABEL: 5 price segments ───────────────────────────────────────────────────
df["label"] = pd.cut(df[price_col], bins=PRICE_BINS, labels=[0,1,2,3,4]).astype(int)
print("\nClass distribution:")
vc = df["label"].value_counts().sort_index()
for k, v in vc.items():
    print(f"  {k} ({PRICE_LABELS[k]}): {v:,}  ({v/len(df)*100:.1f}%)")

# ── EDA PLOT ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].hist(df[price_col] / 1e9, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
axes[0].set_title("Price Distribution (B VND)")
axes[0].set_xlabel("Price (B VND)")

seg_labels = [PRICE_LABELS[i] for i in sorted(PRICE_LABELS)]
vc_full = vc.reindex(range(5), fill_value=0)
axes[1].bar(seg_labels, vc_full.values, color=sns.color_palette("Set2", 5))
axes[1].set_title("Samples per Segment")
axes[1].set_xlabel("Segment")

yr_price = df.groupby("Nam san xuat")[price_col].median() / 1e9
axes[2].plot(yr_price.index, yr_price.values, marker="o", markersize=4, linewidth=1.5, color="purple")
axes[2].set_title("Median Price by Production Year")
axes[2].set_xlabel("Year")
axes[2].set_ylabel("Median Price (B VND)")

plt.suptitle("Vietnam Used Car Market — EDA (bonbanh.com, ~30k listings)", fontsize=13)
plt.tight_layout()
plt.savefig("results/eda_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: results/eda_overview.png")

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
drop_cols = [price_col, "label"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df["label"]

categorical = X.select_dtypes(include=["object"]).columns.tolist()
numeric     = X.select_dtypes(include=["int64","float64","int32"]).columns.tolist()
print(f"\nFeatures: {len(categorical)} categorical + {len(numeric)} numeric")

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ("num", StandardScaler(), numeric),
])
X_enc = preprocess.fit_transform(X)
print(f"After OHE + scaling: {X_enc.shape[1]} dims")

# ── PCA ───────────────────────────────────────────────────────────────────────
pca_full = PCA().fit(X_enc)
explained = np.cumsum(pca_full.explained_variance_ratio_)
n_components = int(np.argmax(explained >= 0.95) + 1)
print(f"PCA: {X_enc.shape[1]} -> {n_components} dims (95% variance retained)")

pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_enc)

# PCA variance plot
plt.figure(figsize=(9, 4))
plt.plot(explained, linewidth=1.5, color="steelblue")
plt.axvline(n_components, color="red", linestyle="--", linewidth=1,
            label=f"n={n_components} (95% var)")
plt.axhline(0.95, color="gray", linestyle=":", linewidth=1)
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA — Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.savefig("results/pca_variance.png", dpi=150)
plt.close()
print("Saved: results/pca_variance.png")

# ── SVM ───────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)
print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

print("Training SVM (RBF kernel)...")
clf = SVC(kernel="rbf", random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred, average="macro")
f1     = f1_score(y_test, y_pred, average="macro")

print(f"\nSVM Results:")
print(f"  Accuracy  : {acc:.3f}  ({acc*100:.1f}%)")
print(f"  Recall    : {recall:.3f}")
print(f"  Macro F1  : {f1:.3f}")
print(f"\nClassification Report:")
present_classes = sorted(y_test.unique())
present_names   = [PRICE_LABELS[k] for k in present_classes]
print(classification_report(y_test, y_pred,
                             labels=present_classes,
                             target_names=present_names))

# ── CONFUSION MATRIX PLOT ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

disp = ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=present_names,
    cmap="Blues", ax=axes[0],
)
axes[0].set_title(f"SVM Confusion Matrix (Acc={acc:.3f})")
axes[0].tick_params(axis="x", rotation=30)

# Per-class F1
report = classification_report(y_test, y_pred, output_dict=True)
f1_per_class = [report[str(k)]["f1-score"] for k in present_classes]
bars = axes[1].barh(present_names, f1_per_class,
                    color=sns.color_palette("Set2", 5))
axes[1].set_xlim(0, 1)
axes[1].set_title("F1-Score per Price Segment")
axes[1].set_xlabel("F1-Score")
for bar, v in zip(bars, f1_per_class):
    axes[1].text(v + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{v:.3f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150)
plt.close()
print("Saved: results/model_comparison.png")

print(f"\nDone. Best segment accuracy: {max(f1_per_class):.3f}")
