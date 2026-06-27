# ============================================================
# TASK 2: MOVIE RATING PREDICTION WITH PYTHON
# CodSoft Data Science Internship
# Dataset: IMDb Movies India (real Kaggle dataset)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
df = pd.read_csv('IMDb Movies India.csv', encoding='latin1')

print("="*55)
print("TASK 2 — MOVIE RATING PREDICTION")
print("="*55)
print(f"\nRaw shape : {df.shape}")
print(f"Columns   : {df.columns.tolist()}")
print(f"\nFirst 3 rows:\n{df.head(3).to_string()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# ── 2. PREPROCESSING ─────────────────────────────────────────
# Drop rows with no rating (target variable)
df = df.dropna(subset=['Rating'])

# --- Year: extract 4-digit year from "(YYYY)" format ---
df['Year'] = df['Year'].str.extract(r'(\d{4})').astype(float)

# --- Duration: extract numeric minutes ---
df['Duration'] = df['Duration'].str.extract(r'(\d+)').astype(float)

# --- Votes: remove commas, convert to int ---
df['Votes'] = df['Votes'].str.replace(',','', regex=False)
df['Votes'] = pd.to_numeric(df['Votes'], errors='coerce')

# Fill numeric NaN with medians
for col in ['Year','Duration','Votes']:
    df[col].fillna(df[col].median(), inplace=True)

# Take only first genre (some cells have "Drama, Comedy" etc.)
df['Genre_primary'] = df['Genre'].str.split(',').str[0].str.strip()
df['Genre_primary'].fillna('Unknown', inplace=True)

# Fill categorical NaN
for col in ['Director','Actor 1','Actor 2','Actor 3']:
    df[col].fillna('Unknown', inplace=True)

# Log-transform votes (heavy right skew)
df['log_votes'] = np.log1p(df['Votes'])

# Encode categoricals
le = LabelEncoder()
df['Genre_enc']    = le.fit_transform(df['Genre_primary'])
df['Director_enc'] = le.fit_transform(df['Director'])
df['Actor1_enc']   = le.fit_transform(df['Actor 1'])

print(f"\nClean shape : {df.shape}")
print(f"Rating range: {df['Rating'].min():.1f} – {df['Rating'].max():.1f}")
print(f"Rating mean : {df['Rating'].mean():.2f}")
print(f"Top genres  : {df['Genre_primary'].value_counts().head(8).to_dict()}")

# Drop any remaining NaN in model features
model_cols = ['Year','Duration','Genre_enc','log_votes','Director_enc','Actor1_enc','Rating']
df = df.dropna(subset=model_cols)
print(f"Shape after dropping remaining NaN: {df.shape}")

# ── 3. EDA ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('IMDb India Movies – Exploratory Data Analysis',
             fontsize=14, fontweight='bold')

# Rating distribution
df['Rating'].hist(bins=30, color='steelblue', edgecolor='white', ax=axes[0,0])
axes[0,0].axvline(df['Rating'].mean(), color='red', linestyle='--', lw=2,
                  label=f'Mean={df["Rating"].mean():.2f}')
axes[0,0].set_title('Rating Distribution')
axes[0,0].set_xlabel('IMDb Rating'); axes[0,0].legend()

# Top genres by avg rating
top_genres = df['Genre_primary'].value_counts().head(10).index
genre_avg  = df[df['Genre_primary'].isin(top_genres)].groupby(
    'Genre_primary')['Rating'].mean().sort_values()
genre_avg.plot(kind='barh', color='coral', ax=axes[0,1])
axes[0,1].set_title('Avg Rating by Genre (Top 10)')
axes[0,1].set_xlabel('Average Rating')

# Rating vs log(Votes)
axes[0,2].scatter(df['log_votes'], df['Rating'], alpha=0.2, s=8, color='teal')
axes[0,2].set_title('Rating vs log(Votes)')
axes[0,2].set_xlabel('log(Votes)'); axes[0,2].set_ylabel('Rating')

# Rating trend over years
yr = df.groupby('Year')['Rating'].agg(['mean','count']).reset_index()
yr = yr[yr['count'] >= 5]
axes[1,0].plot(yr['Year'], yr['mean'], color='purple', lw=2)
axes[1,0].fill_between(yr['Year'], yr['mean']-0.3, yr['mean']+0.3,
                        alpha=0.2, color='purple')
axes[1,0].set_title('Avg Rating Trend Over Years')
axes[1,0].set_xlabel('Year'); axes[1,0].set_ylabel('Avg Rating')

# Duration vs Rating
axes[1,1].scatter(df['Duration'], df['Rating'], alpha=0.2, s=8, color='darkorange')
axes[1,1].set_title('Rating vs Duration (min)')
axes[1,1].set_xlabel('Duration (minutes)'); axes[1,1].set_ylabel('Rating')

# Votes distribution
df['log_votes'].hist(bins=30, color='mediumpurple', edgecolor='white', ax=axes[1,2])
axes[1,2].set_title('log(Votes) Distribution')
axes[1,2].set_xlabel('log(Votes)')

plt.tight_layout()
plt.savefig('movie_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved] movie_eda.png")

# ── 4. MODEL TRAINING ────────────────────────────────────────
features = ['Year','Duration','Genre_enc','log_votes','Director_enc','Actor1_enc']
X = df[features]
y = df['Rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

models = {
    'Linear Regression':  LinearRegression(),
    'Random Forest':      RandomForestRegressor(n_estimators=200,
                              max_depth=10, random_state=42, n_jobs=-1),
    'Gradient Boosting':  GradientBoostingRegressor(n_estimators=200,
                              learning_rate=0.05, max_depth=5, random_state=42)
}

results = {}
print(f"\n{'Model':<22} {'RMSE':>7} {'MAE':>7} {'R²':>7}")
print("─"*46)
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    results[name] = {'model':model,'preds':preds,'RMSE':rmse,'MAE':mae,'R2':r2}
    print(f"{name:<22} {rmse:>7.4f} {mae:>7.4f} {r2:>7.4f}")

best = min(results, key=lambda k: results[k]['RMSE'])
print(f"\n★  Best Model: {best}  (RMSE={results[best]['RMSE']:.4f})")

# ── 5. ACTUAL vs PREDICTED ───────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Movie Rating – Actual vs Predicted', fontsize=14, fontweight='bold')
for ax, (name, res) in zip(axes, results.items()):
    ax.scatter(y_test, res['preds'], alpha=0.35, s=12, color='steelblue')
    lo = min(y_test.min(), res['preds'].min()) - 0.2
    hi = max(y_test.max(), res['preds'].max()) + 0.2
    ax.plot([lo,hi],[lo,hi],'r--',lw=1.5)
    ax.set_title(f'{name}\nRMSE={res["RMSE"]:.3f}  R²={res["R2"]:.3f}')
    ax.set_xlabel('Actual Rating'); ax.set_ylabel('Predicted Rating')
plt.tight_layout()
plt.savefig('movie_actual_vs_pred.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] movie_actual_vs_pred.png")

# ── 6. FEATURE IMPORTANCE ────────────────────────────────────
rf  = results['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=features).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
imp.plot(kind='barh', color='darkorange', ax=axes[0])
axes[0].set_title('Random Forest – Feature Importances', fontweight='bold')

# Residuals for best model
res_vals = y_test - results[best]['preds']
axes[1].scatter(results[best]['preds'], res_vals, alpha=0.4, s=12, color='purple')
axes[1].axhline(0, color='red', linestyle='--', lw=1.5)
axes[1].set_xlabel('Predicted Rating'); axes[1].set_ylabel('Residual')
axes[1].set_title(f'{best} – Residual Plot', fontweight='bold')

plt.tight_layout()
plt.savefig('movie_importance_residual.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] movie_importance_residual.png")
print("\nTask 2 complete ✓")
