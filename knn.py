import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_excel("bienetre.xlsx")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

# =========================
# 5. Cross-validation + recherche du meilleur K
# =========================

param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# GridSearchCV = validation croisée + tuning

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

from sklearn.model_selection import train_test_split
# Variable cible
y = df["target"]

# Variables explicatives
X = df.drop(columns=["target"])
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

grid.fit(X_train, y_train)

# =========================
# 6. Résultats CV
# =========================

print("\n===== MEILLEURS PARAMÈTRES =====")
print(grid.best_params_)

print("\n===== MEILLEUR SCORE CV =====")
print(grid.best_score_)

# =========================
# 7. Évaluation sur le test set
# =========================

best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

print("\n===== ACCURACY TEST =====")
print(accuracy_score(y_test, y_pred))

print("\n===== MATRICE DE CONFUSION =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# =========================
# 8. Exemple de prédiction
# =========================

nouvelle_donnee = X.iloc[[0]]

prediction = best_model.predict(nouvelle_donnee)

print("\n===== PRÉDICTION =====")
print(prediction)