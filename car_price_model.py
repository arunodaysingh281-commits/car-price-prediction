"""
Car Price Prediction: which car features drive price?
Data: CarPrice_Assignment.csv (205 cars, 25 features)

Linear and Ridge regression are written from scratch with NumPy (no scikit-learn),
so every step (scaling, closed-form fit, cross-validation, metrics) is visible.

Run:  pip install pandas numpy matplotlib
      python car_price_model.py
Charts are saved to the 'charts' folder.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
os.makedirs("charts", exist_ok=True)
SEED = 42
BLUE, ORANGE, GREY = "#1F5FA8", "#D9731A", "#9aa3ad"

# ---------- 1. Load and clean ----------
df = pd.read_csv("data/CarPrice_Assignment.csv")
print(f"Rows: {len(df)}   Columns: {df.shape[1]}   "
      f"Missing values: {df.isna().sum().sum()}   Duplicates: {df.duplicated().sum()}")

# Brand is the first word of CarName. Fix the misspellings found in the raw data.
df["brand"] = df["CarName"].str.split().str[0].str.lower().replace({
    "maxda": "mazda", "porcshce": "porsche", "toyouta": "toyota",
    "vokswagen": "volkswagen", "vw": "volkswagen"})
print(f"Brands after cleaning: {df['brand'].nunique()} (was {df['CarName'].str.split().str[0].str.lower().nunique()})")

# Text counts to numbers ("four" -> 4)
words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12}
df["cylinders"] = df["cylindernumber"].map(words)
df["doors"] = df["doornumber"].map(words)

# ---------- 2. Exploratory analysis ----------
numeric = ["wheelbase", "carlength", "carwidth", "carheight", "curbweight", "enginesize",
           "boreratio", "stroke", "compressionratio", "horsepower", "peakrpm",
           "citympg", "highwaympg", "cylinders", "symboling"]
corr = df[numeric + ["price"]].corr()["price"].drop("price").sort_values()
print("\nCorrelation with price:\n", corr.round(2).to_string())

brand_price = df.groupby("brand")["price"].median().sort_values()
print("\nMedian price by brand (lowest 3, highest 3):")
print(brand_price.head(3).round(0).to_dict(), brand_price.tail(3).round(0).to_dict())

# ---------- 3. Features ----------
categorical = ["fueltype", "aspiration", "carbody", "drivewheel", "enginelocation", "brand"]
X_all = pd.get_dummies(df[numeric + categorical], columns=categorical, drop_first=True, dtype=float)
y_all = np.log(df["price"].to_numpy())   # price is right-skewed, so model log(price)

rng = np.random.default_rng(SEED)
idx = rng.permutation(len(df))
n_test = int(0.2 * len(df))
test, train = idx[:n_test], idx[n_test:]


# ---------- 4. Models written from scratch ----------
def fit_ridge(X, y, alpha):
    """Closed-form ridge: w = (X'X + aI)^-1 X'y. alpha=0 is ordinary least squares.
    Features are standardised on the training rows; the intercept is not penalised."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    penalty = alpha * np.eye(Z.shape[1])
    penalty[0, 0] = 0
    w = np.linalg.solve(Z.T @ Z + penalty, Z.T @ y)
    return {"w": w, "mu": mu, "sd": sd}


def predict(model, X):
    Z = np.c_[np.ones(len(X)), (X - model["mu"]) / model["sd"]]
    return Z @ model["w"]


def metrics(y_true_log, y_pred_log):
    """Scores on the real price scale (dollars), not the log scale."""
    t, p = np.exp(y_true_log), np.exp(y_pred_log)
    r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    return {"R2": r2, "RMSE": np.sqrt(((t - p) ** 2).mean()),
            "MAE": np.abs(t - p).mean(), "MAPE %": (np.abs(t - p) / t).mean() * 100}


def cv_score(X, y, alpha, k=5):
    """Mean k-fold R2 on the training rows only (used to pick alpha)."""
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(X)), k)
    scores = []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(X)), f)
        m = fit_ridge(X[tr], y[tr], alpha)
        scores.append(metrics(y[f], predict(m, X[f]))["R2"])
    return np.mean(scores)


# Pick ridge alpha by 5-fold cross-validation on the training set
X = X_all.to_numpy()
alphas = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]
cv = {a: cv_score(X[train], y_all[train], a) for a in alphas}
best_alpha = max(cv, key=cv.get)
print("\n5-fold CV R2 by ridge alpha:", {a: round(float(s), 3) for a, s in cv.items()})
print(f"Best alpha: {best_alpha}")

# Compare models on the untouched 20% test set
simple_cols = ["enginesize"]
top_cols = ["enginesize", "curbweight", "horsepower", "carwidth", "highwaympg"]
results = {}
results["Baseline (average price)"] = metrics(y_all[test], np.full(len(test), y_all[train].mean()))
for name, cols, alpha in [
        ("Simple linear (engine size)", simple_cols, 0),
        ("Multiple linear (top 5 features)", top_cols, 0),
        (f"Ridge, all features (alpha={best_alpha})", list(X_all.columns), best_alpha)]:
    Xc = X_all[cols].to_numpy()
    m = fit_ridge(Xc[train], y_all[train], alpha)
    results[name] = metrics(y_all[test], predict(m, Xc[test]))
    if cols == list(X_all.columns):
        final_model, final_pred = m, predict(m, Xc[test])

res = pd.DataFrame(results).T
print(f"\n===== Test-set results ({len(test)} cars never seen in training) =====")
print(res.round({"R2": 3, "RMSE": 0, "MAE": 0, "MAPE %": 1}).to_string())

# ---------- 5. What drives price? ----------
coef = pd.Series(final_model["w"][1:], index=X_all.columns)
top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(12)
print("\nStrongest drivers (standardised coefficients on log price):")
print(top.round(3).to_string())

# ---------- 6. Charts ----------
# 6a. Price distribution
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(df["price"] / 1000, bins=30, color=BLUE)
ax.axvline(df["price"].median() / 1000, color=ORANGE, lw=2)
ax.text(df["price"].median() / 1000 + 0.5, ax.get_ylim()[1] * 0.9,
        f"median ${df['price'].median():,.0f}", color=ORANGE)
ax.set_xlabel("Price ($ thousands)")
ax.set_title("Car prices are right-skewed, so the model predicts log(price)", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("charts/1_price_distribution.png", dpi=150); plt.close(fig)

# 6b. Correlation with price
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(corr.index, corr.values, color=[BLUE if v > 0 else ORANGE for v in corr.values])
for i, v in enumerate(corr.values):
    ax.text(v + (0.02 if v > 0 else -0.02), i, f"{v:.2f}", va="center",
            ha="left" if v > 0 else "right", fontsize=8)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-1, 1)
ax.set_title("Correlation of each numeric feature with price", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("charts/2_correlation.png", dpi=150); plt.close(fig)

# 6c. Median price by brand
fig, ax = plt.subplots(figsize=(8, 5))
colors = [ORANGE if v > 20000 else BLUE for v in brand_price.values]
ax.barh(brand_price.index, brand_price.values / 1000, color=colors)
ax.set_xlabel("Median price ($ thousands)")
ax.set_title("Brand matters: luxury brands (orange) cost 2-4x more", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("charts/3_brand_price.png", dpi=150); plt.close(fig)

# 6d. Actual vs predicted on test set
actual, pred = np.exp(y_all[test]), np.exp(final_pred)
r2 = results[f"Ridge, all features (alpha={best_alpha})"]["R2"]
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(actual / 1000, pred / 1000, color=BLUE, alpha=0.8)
lim = [0, max(actual.max(), pred.max()) / 1000 * 1.05]
ax.plot(lim, lim, color=GREY, ls="--")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Actual price ($K)"); ax.set_ylabel("Predicted price ($K)")
ax.set_title(f"Test set: actual vs predicted (R² = {r2:.2f})", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("charts/4_actual_vs_predicted.png", dpi=150); plt.close(fig)

# 6e. Model comparison
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(res.index, res["R2"].clip(lower=0), color=[GREY, BLUE, BLUE, ORANGE])
for i, v in enumerate(res["R2"]):
    ax.text(max(v, 0) + 0.01, i, f"R² {v + 0.0:.2f}".replace("-0.00", "0.00"), va="center")
ax.set_xlim(0, 1.1); ax.invert_yaxis()
ax.set_title("Model comparison on the test set", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("charts/5_model_comparison.png", dpi=150); plt.close(fig)

print("\nCharts saved to the 'charts' folder.")
