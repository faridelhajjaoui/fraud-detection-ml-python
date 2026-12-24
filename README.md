# Détection de Fraude Financière par Machine Learning 💳🛡️

Étude comparative de **4 algorithmes de Machine Learning** sous **Python** visant à identifier le meilleur modèle pour détecter les transactions financières frauduleuses dans un contexte de **données fortement déséquilibrées** (~5 % de fraude) et réalistes (chevauchement entre comportements normaux et frauduleux).

## Objectifs du projet
* Simuler un jeu de données réaliste de **2 000 transactions financières** (montant en DH, heure, fréquence sur 24h, distance habituelle) avec bruit et chevauchement.
* Comparer des approches **supervisées** (`LogisticRegression`, `RandomForest`, `XGBoost`) et **non supervisée** (`IsolationForest`).
* Analyser l'arbitrage métier entre **détection maximale de la fraude (Recall)** et **réduction des fausses alertes (Precision)**.

## Technologies & Bibliothèques
* **Langage :** Python 3
* **Data Science :** `Pandas`, `NumPy`
* **Machine Learning :** `Scikit-learn`, `XGBoost`
* **Visualisation :** `Matplotlib`, `Seaborn`

## Résultats comparatifs (Jeu de test stratifié)

| Modèle | Precision (%) | Recall (%) | F1-Score (%) | AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Régression Logistique** | 30.14 % | **88.00 %** | 44.90 % | **0.965** |
| **Random Forest** | **59.26 %** | 64.00 % | **61.54 %** | 0.955 |
| **Isolation Forest** *(non supervisé)* | 48.48 % | 64.00 % | 55.17 % | 0.932 |
| **XGBoost** | 51.43 % | 72.00 % | 60.00 % | 0.952 |

### Analyse métier (Quel modèle choisir ?)
* **Régression Logistique (`class_weight='balanced'`)** : Meilleur **Recall (88 %)** et **AUC (0.965)** — idéal si la priorité absolue est de bloquer un maximum de fraudes, malgré un taux élevé de faux positifs.
* **Random Forest** : Meilleure **Precision (59.26 %)** et meilleur **F1-Score (61.54 %)** — offre le meilleur équilibre en limitant le blocage abusif de cartes de clients légitimes.
* **XGBoost** : Excellent compromis intermédiaire (**Recall = 72 %**, **F1-Score = 60 %**), très performant pour un déploiement en production avec ajustement du seuil de décision.
* **Isolation Forest** : Résultat remarquable (**AUC = 0.932**) sans aucune étiquette préalable (*unsupervised*), précieux pour détecter de nouveaux schémas de fraude inconnus.

## Structure du projet
* `fraude_financiere_ml.py` : Génération du dataset, entraînement des 4 modèles, évaluation et export des graphiques.
* `transactions_fraude.csv` : Base de données simulée des 2 000 transactions.
* `fig1_roc_fraude_4models.png` : Courbes ROC comparatives (300 DPI).
* `fig2_comparaison_metriques_4models.png` : Comparaison visuelle des métriques clés (`Precision`, `Recall`, `F1-Score`).

## Auteur
**EL HAJJAOUI FARID**  
Master d'Excellence : Banque, Finance et Actuariat (BFA) — USMBA Fès, Maroc
