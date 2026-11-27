"""Classificador k-NN (com StandardScaler) para o valor de cada moeda."""
from collections import Counter

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C


def treinar(X, y):
    """Treina o k-NN. Escolhe k (e o tipo de peso) por validação cruzada quando há amostras suficientes.

    Retorna (modelo, info) onde info traz k escolhido e acurácia de validação cruzada.
    """
    X, y = np.asarray(X), np.asarray(y)
    if len(y) < 2:
        raise ValueError("Poucas moedas rotuladas para treinar o classificador.")
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    contagem = Counter(y.tolist())
    cv = min(5, min(contagem.values()))

    if cv >= 2:
        k_max = max(1, int(len(y) * (cv - 1) / cv) - 1)
        ks = [k for k in C.K_CANDIDATOS if k <= k_max] or [1]
        grade = {"knn__n_neighbors": ks, "knn__weights": ["uniform", "distance"]}
        busca = GridSearchCV(pipe, grade, scoring="accuracy",
                             cv=StratifiedKFold(cv, shuffle=True, random_state=C.SEMENTE))
        busca.fit(X, y)
        info = {"k": busca.best_params_["knn__n_neighbors"],
                "pesos": busca.best_params_["knn__weights"],
                "acuracia_cv": float(busca.best_score_), "cv": cv,
                "n_treino": int(len(y)), "classes": dict(sorted(contagem.items()))}
        return busca.best_estimator_, info

    # Alguma classe tem 1 única amostra: validação cruzada impossível.
    pipe.set_params(knn__n_neighbors=1).fit(X, y)
    info = {"k": 1, "pesos": "uniform", "acuracia_cv": None, "cv": 0,
            "n_treino": int(len(y)), "classes": dict(sorted(contagem.items()))}
    return pipe, info


def prever(modelo, X):
    if len(X) == 0:
        return []
    return [int(v) for v in modelo.predict(np.asarray(X))]


def salvar(modelo, info, caminho):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": modelo, "info": info}, caminho)


def carregar(caminho):
    d = joblib.load(caminho)
    return d["modelo"], d["info"]
