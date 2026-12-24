import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)

# =========================================================
# 0. إنشاء مجلد المشروع فـ سطح المكتب (Desktop)
# =========================================================
dossier = os.path.join(os.path.expanduser("~"), "Desktop", "Fraud_Detection_GitHub")
os.makedirs(dossier, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)

# =========================================================
# 1. إنشاء بيانات واقعية للمعاملات المالية (2000 معاملة، ~4% غش)
# =========================================================
np.random.seed(42)
n_total = 2000
n_fraude = 80
n_normal = n_total - n_fraude

normal = pd.DataFrame({
    "Montant_DH": np.random.exponential(scale=1200, size=n_normal) + 50,
    "Heure": np.random.randint(8, 22, size=n_normal),
    "Nb_Transactions_24h": np.random.poisson(lam=2, size=n_normal) + 1,
    "Distance_Habituelle_km": np.random.exponential(scale=15, size=n_normal),
    "Fraude": 0
})

fraude = pd.DataFrame({
    "Montant_DH": np.random.uniform(6000, 35000, size=n_fraude),
    "Heure": np.random.choice([0, 1, 2, 3, 4, 23], size=n_fraude),
    "Nb_Transactions_24h": np.random.randint(6, 15, size=n_fraude),
    "Distance_Habituelle_km": np.random.uniform(100, 1500, size=n_fraude),
    "Fraude": 1
})

df = pd.concat([normal, fraude], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv(os.path.join(dossier, "transactions_fraude.csv"), index=False)

# =========================================================
# 2. تقسيم الداتا وتوحيد المقاييس
# =========================================================
X = df.drop("Fraude", axis=1)
y = df["Fraude"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# حساب نسبة عدم التوازن باش نعطيوها لـ XGBoost
ratio = (y_train == 0).sum() / (y_train == 1).sum()

# =========================================================
# 3. تدريب 4 موديلات مختلفة
# =========================================================
# 1. Régression Logistique
lr = LogisticRegression(class_weight="balanced", random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
y_score_lr = lr.predict_proba(X_test_scaled)[:, 1]

# 2. Random Forest
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_score_rf = rf.predict_proba(X_test)[:, 1]

# 3. Isolation Forest (Non supervisé)
iso = IsolationForest(contamination=0.04, random_state=42)
iso.fit(X_train_scaled)
y_pred_iso = np.where(iso.predict(X_test_scaled) == -1, 1, 0)
y_score_iso = -iso.decision_function(X_test_scaled)

# 4. XGBoost (مع معالجة عدم توازن البيانات)
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=ratio,
    eval_metric="logloss",
    random_state=42
)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
y_score_xgb = xgb.predict_proba(X_test)[:, 1]

# =========================================================
# 4. مقارنة الأداء (Precision, Recall, F1, AUC)
# =========================================================
models = [
    ("Régression Logistique", y_pred_lr, y_score_lr),
    ("Random Forest", y_pred_rf, y_score_rf),
    ("Isolation Forest", y_pred_iso, y_score_iso),
    ("XGBoost", y_pred_xgb, y_score_xgb),
]

results = []
plt.figure(figsize=(8, 5.5))
colors = ["#d35400", "#27ae60", "#8e44ad", "#2980b9"]

for (name, y_pred, y_score), color in zip(models, colors):
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    results.append({
        "Modèle": name,
        "Precision (%)": round(precision_score(y_test, y_pred) * 100, 2),
        "Recall (%)": round(recall_score(y_test, y_pred) * 100, 2),
        "F1-Score (%)": round(f1_score(y_test, y_pred) * 100, 2),
        "AUC": round(roc_auc, 3),
    })
    plt.plot(fpr, tpr, color=color, lw=2.2, label=f"{name} (AUC = {roc_auc:.3f})")

results_df = pd.DataFrame(results)
print("=== Comparaison des 4 modèles : Détection de Fraude ===")
print(results_df.to_string(index=False))

# حفظ منحنى ROC
plt.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.5, linestyle="--", label="Aléatoire (AUC = 0.500)")
plt.title("Courbes ROC : Comparaison de 4 modèles anti-fraude", fontsize=12, fontweight="bold")
plt.xlabel("Taux de faux positifs (FPR)")
plt.ylabel("Taux de vrais positifs (TPR / Recall)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(dossier, "fig1_roc_fraude_4models.png"), dpi=300)
plt.close()

# رسم مقارنة المقاييس
melted = results_df.melt(id_vars="Modèle", value_vars=["Precision (%)", "Recall (%)", "F1-Score (%)"])
plt.figure(figsize=(9, 5))
sns.barplot(data=melted, x="Modèle", y="value", hue="variable", palette="viridis")
plt.title("Comparaison des métriques clés : 4 modèles (Fraude financière)", fontsize=12, fontweight="bold")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.legend(title="Métrique")
plt.tight_layout()
plt.savefig(os.path.join(dossier, "fig2_comparaison_metriques_4models.png"), dpi=300)
plt.close()

print(f"\n✅ كلشي واجد! سير لـ Bureau وحل المجلد: Fraud_Detection_GitHub")