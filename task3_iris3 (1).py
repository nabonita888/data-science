# ============================================================
# TASK 3: IRIS FLOWER CLASSIFICATION
# CodSoft Data Science Internship
# Dataset: IRIS.csv (Kaggle – arshid/iris-flower-dataset)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
df = pd.read_csv('IRIS.csv')

print("="*55)
print("TASK 3 — IRIS FLOWER CLASSIFICATION")
print("="*55)
print(f"\nShape   : {df.shape}")
print(f"Columns : {df.columns.tolist()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nClass distribution:\n{df['species'].value_counts()}")
print(f"\nMissing values: {df.isnull().sum().sum()}")
print(f"\nDescriptive stats:\n{df.describe().round(3)}")

# ── 2. EDA ───────────────────────────────────────────────────
palette  = {'Iris-setosa':'#e74c3c','Iris-versicolor':'#3498db','Iris-virginica':'#2ecc71'}
features = ['sepal_length','sepal_width','petal_length','petal_width']

# Pair plot
g = sns.pairplot(df, hue='species', palette=palette, diag_kind='kde',
                 plot_kws={'alpha':0.6})
g.figure.suptitle('Iris – Pair Plot', y=1.02, fontsize=14, fontweight='bold')
g.figure.savefig('iris_pairplot.png', dpi=130, bbox_inches='tight')
plt.close()
print("\n[Saved] iris_pairplot.png")

# Box plots + violin plots
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle('Iris – Feature Distributions by Species', fontsize=14, fontweight='bold')
for col, (ax_box, ax_vio) in zip(features, zip(axes[0], axes[1])):
    sns.boxplot(data=df, x='species', y=col, palette=palette, ax=ax_box)
    ax_box.set_title(col.replace('_',' ').title())
    ax_box.set_xlabel('')
    ax_box.tick_params(axis='x', rotation=20)

    sns.violinplot(data=df, x='species', y=col, palette=palette,
                   inner='quartile', ax=ax_vio)
    ax_vio.set_xlabel('')
    ax_vio.tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.savefig('iris_boxviolin.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] iris_boxviolin.png")

# Correlation heatmap
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(df[features].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            ax=axes[0], square=True)
axes[0].set_title('Feature Correlation Matrix', fontweight='bold')

# Scatter: petal length vs petal width (most discriminative)
for species, grp in df.groupby('species'):
    axes[1].scatter(grp['petal_length'], grp['petal_width'],
                    label=species, alpha=0.7, s=50, color=palette[species])
axes[1].set_xlabel('Petal Length (cm)'); axes[1].set_ylabel('Petal Width (cm)')
axes[1].set_title('Petal Length vs Petal Width', fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('iris_corr_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] iris_corr_scatter.png")

# ── 3. PREPROCESSING ─────────────────────────────────────────
le = LabelEncoder()
X  = df[features]
y  = le.fit_transform(df['species'])   # 0=setosa, 1=versicolor, 2=virginica

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# ── 4. MODELS ────────────────────────────────────────────────
models = {
    'Logistic Regression':    LogisticRegression(max_iter=1000, random_state=42),
    'K-Nearest Neighbors':    KNeighborsClassifier(n_neighbors=5),
    'Support Vector Machine': SVC(kernel='rbf', C=10, gamma=0.1,
                                  probability=True, random_state=42),
    'Random Forest':          RandomForestClassifier(n_estimators=200,
                                  random_state=42)
}

results = {}
print(f"\n{'Model':<26} {'CV Acc':>8} {'±':>6} {'Test Acc':>10}")
print("─"*55)
for name, model in models.items():
    cv  = cross_val_score(model, X_scaled, y, cv=5)
    model.fit(X_train, y_train)
    pred= model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    results[name] = {'model':model,'preds':pred,'cv':cv,'acc':acc}
    print(f"{name:<26} {cv.mean():>8.4f} {cv.std():>6.4f} {acc:>10.4f}")

best = max(results, key=lambda k: results[k]['acc'])
print(f"\n★  Best Model: {best}  (Test Acc = {results[best]['acc']:.4f})")
print(f"\nDetailed Report – {best}:")
print(classification_report(y_test, results[best]['preds'],
      target_names=le.classes_))

# ── 5. CONFUSION MATRICES ────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Iris – Confusion Matrices (all models)', fontsize=14, fontweight='bold')
for ax, (name, res) in zip(axes.flat, results.items()):
    cm = confusion_matrix(y_test, res['preds'])
    ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot(
        ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name}\nAcc: {res["acc"]:.4f}')
    ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig('iris_confusion.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] iris_confusion.png")

# ── 6. FEATURE IMPORTANCE + CV COMPARISON ───────────────────
rf  = results['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=features).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
imp.plot(kind='barh', color=['#e74c3c','#e67e22','#3498db','#2ecc71'], ax=axes[0])
axes[0].set_title('Random Forest – Feature Importances', fontweight='bold')
axes[0].set_xlabel('Importance')

names = list(results.keys())
cv_means = [results[n]['cv'].mean() for n in names]
cv_stds  = [results[n]['cv'].std()  for n in names]
colors_bar = ['#3498db','#e67e22','#9b59b6','#2ecc71']
axes[1].barh(names, cv_means, xerr=cv_stds, color=colors_bar,
             capsize=6, edgecolor='black', alpha=0.85)
axes[1].set_title('5-Fold CV Accuracy Comparison', fontweight='bold')
axes[1].set_xlabel('CV Accuracy')
axes[1].set_xlim(0.8, 1.02)
for i,(m,s) in enumerate(zip(cv_means,cv_stds)):
    axes[1].text(m+s+0.002, i, f'{m:.4f}', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('iris_importance_cv.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] iris_importance_cv.png")
print("\nTask 3 complete ✓")
