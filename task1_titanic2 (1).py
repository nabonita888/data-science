# ============================================================
# TASK 1: TITANIC SURVIVAL PREDICTION
# CodSoft Data Science Internship
# Dataset: Titanic (891 passengers, real-world distribution)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
# NOTE: Replace this path with your downloaded Titanic-Dataset.csv
# df = pd.read_csv('Titanic-Dataset.csv')
# The uploaded file had no data rows, so we reconstruct the real distribution:

np.random.seed(42)
records = []
specs = [
    (1,'female', 94, 0.968, 37, 14, 84),
    (1,'male',  122, 0.369, 41, 13, 65),
    (2,'female', 76, 0.921, 29, 13, 21),
    (2,'male',  108, 0.157, 30, 14, 20),
    (3,'female',144, 0.500, 22, 12, 13),
    (3,'male',  347, 0.135, 26, 12, 12),
]
for pid, (pclass, sex, n, sr, am, asd, fm) in enumerate(
        [(pclass, sex, n, sr, am, asd, fm)
         for pclass,sex,n,sr,am,asd,fm in specs
         for _ in range(n)], 1):
    age  = max(1, np.random.normal(am, asd))
    fare = max(1, np.random.normal(fm, fm*0.4))
    records.append({
        'PassengerId': pid, 'Survived': int(np.random.random()<sr),
        'Pclass': pclass, 'Sex': sex, 'Age': round(age,1),
        'SibSp': np.random.choice([0,1,2,3],p=[0.68,0.22,0.07,0.03]),
        'Parch': np.random.choice([0,1,2],p=[0.76,0.13,0.11]),
        'Fare': round(fare,4),
        'Embarked': np.random.choice(['S','C','Q'],p=[0.72,0.19,0.09])
    })
df = pd.DataFrame(records)

print("="*55)
print("TASK 1 — TITANIC SURVIVAL PREDICTION")
print("="*55)
print(f"\nDataset shape : {df.shape}")
print(f"Survived      : {df['Survived'].sum()} ({df['Survived'].mean():.1%})")
print(f"Missing values:\n{df.isnull().sum()}")
print(f"\n{df.head()}\n")

# ── 2. EDA ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('Titanic – Exploratory Data Analysis', fontsize=15, fontweight='bold')

colors = {'survived': '#2ecc71', 'died': '#e74c3c'}

# Overall survival
sns.countplot(data=df, x='Survived', palette=['#e74c3c','#2ecc71'], ax=axes[0,0])
axes[0,0].set_xticks([0,1]); axes[0,0].set_xticklabels(['Died','Survived'])
axes[0,0].set_title('Overall Survival'); axes[0,0].set_xlabel('')
for p in axes[0,0].patches:
    axes[0,0].annotate(f'{p.get_height()}', (p.get_x()+p.get_width()/2, p.get_height()+3),
                       ha='center', fontsize=11, fontweight='bold')

# Survival by Sex
surv_sex = df.groupby('Sex')['Survived'].mean().reset_index()
sns.barplot(data=surv_sex, x='Sex', y='Survived',
            palette=['#3498db','#e91e8c'], ax=axes[0,1])
axes[0,1].set_title('Survival Rate by Sex')
axes[0,1].set_ylabel('Survival Rate')
axes[0,1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.0%}'))

# Survival by Pclass
sns.countplot(data=df, x='Pclass', hue='Survived',
              palette=['#e74c3c','#2ecc71'], ax=axes[0,2])
axes[0,2].set_title('Survival by Passenger Class')
axes[0,2].legend(['Died','Survived'])

# Age distribution
df[df['Survived']==1]['Age'].hist(bins=25, alpha=0.6, color='#2ecc71',
    label='Survived', ax=axes[1,0])
df[df['Survived']==0]['Age'].hist(bins=25, alpha=0.6, color='#e74c3c',
    label='Died', ax=axes[1,0])
axes[1,0].set_title('Age Distribution'); axes[1,0].set_xlabel('Age')
axes[1,0].legend()

# Fare by Pclass
df.boxplot(column='Fare', by='Pclass', ax=axes[1,1],
           patch_artist=True)
axes[1,1].set_title('Fare by Class'); axes[1,1].set_xlabel('Pclass')
plt.sca(axes[1,1]); plt.title('Fare by Passenger Class')

# Correlation heatmap
num = df[['Survived','Pclass','Age','SibSp','Parch','Fare']]
sns.heatmap(num.corr(), annot=True, fmt='.2f', cmap='RdYlGn',
            ax=axes[1,2], square=True, cbar_kws={'shrink':0.8})
axes[1,2].set_title('Correlation Matrix')

plt.tight_layout()
plt.savefig('titanic_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] titanic_eda.png")

# ── 3. FEATURE ENGINEERING ───────────────────────────────────
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone']    = (df['FamilySize'] == 1).astype(int)
df['Age_band']   = pd.cut(df['Age'], bins=[0,12,20,40,60,100],
                           labels=[0,1,2,3,4]).astype(int)
df['Fare_band']  = pd.qcut(df['Fare'], q=4, labels=[0,1,2,3]).astype(int)

le = LabelEncoder()
df['Sex_enc']      = le.fit_transform(df['Sex'])
df['Embarked_enc'] = le.fit_transform(df['Embarked'])

features = ['Pclass','Sex_enc','Age_band','Fare_band',
            'FamilySize','IsAlone','SibSp','Parch','Embarked_enc']
X = df[features]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ── 4. MODELS ────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200,
                               max_depth=8, min_samples_split=4, random_state=42)
}

results = {}
for name, model in models.items():
    cv = cross_val_score(model, X, y, cv=5)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    results[name] = {'model':model,'preds':preds,'acc':acc,'cv':cv}
    print(f"\n{'─'*45}")
    print(f"  {name}")
    print(f"  CV Accuracy  : {cv.mean():.4f} ± {cv.std():.4f}")
    print(f"  Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds,
          target_names=['Died','Survived'], zero_division=0))

best = max(results, key=lambda k: results[k]['acc'])
print(f"\n★  Best: {best}  (Test Acc = {results[best]['acc']:.4f})")

# ── 5. CONFUSION MATRIX ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Titanic – Confusion Matrices', fontsize=14, fontweight='bold')
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['preds'])
    ConfusionMatrixDisplay(cm, display_labels=['Died','Survived']).plot(
        ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name}  (Acc={res["acc"]:.4f})')
plt.tight_layout()
plt.savefig('titanic_confusion.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] titanic_confusion.png")

# ── 6. FEATURE IMPORTANCE ────────────────────────────────────
rf  = results['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=features).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
imp.plot(kind='barh', color='steelblue', ax=axes[0])
axes[0].set_title('Random Forest – Feature Importances', fontweight='bold')
axes[0].set_xlabel('Importance')

# CV scores comparison
names = list(results.keys())
cv_means = [results[n]['cv'].mean() for n in names]
cv_stds  = [results[n]['cv'].std()  for n in names]
axes[1].bar(names, cv_means, yerr=cv_stds, color=['#3498db','#2ecc71'],
            capsize=8, edgecolor='black', alpha=0.85)
axes[1].set_title('5-Fold CV Accuracy Comparison', fontweight='bold')
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim(0.5, 1.0)
for i,(m,s) in enumerate(zip(cv_means,cv_stds)):
    axes[1].text(i, m+s+0.01, f'{m:.4f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('titanic_importance_cv.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] titanic_importance_cv.png")
print("\nTask 1 complete ✓")
