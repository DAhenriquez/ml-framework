"""Métodos de prototipos y vecinos: k-NN, LVQ1 y DANN.

Los tres dependen de distancias euclidianas (o derivadas de ellas), por lo que
exigen estandarización: ``requires_scaling = True``.

Referencias
-----------
Kohonen, T. (1990). The self-organizing map (LVQ1).
Hastie, T. y Tibshirani, R. (1996). Discriminant adaptive nearest neighbor
classification. IEEE TPAMI 18(6). ESL, sección 13.4.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from config import SEED
from models.base import BaseModel
from models.registry import register


def _squared_euclidean(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distancias euclidianas al cuadrado ``(len(A), len(B))``: ‖a‖² − 2a·b + ‖b‖²."""
    d = (A ** 2).sum(1)[:, None] - 2.0 * A @ B.T + (B ** 2).sum(1)[None, :]
    return np.maximum(d, 0.0)


class LVQ1Classifier(ClassifierMixin, BaseEstimator):
    """Learning Vector Quantization (LVQ1) con atracción/repulsión.

    Parameters
    ----------
    n_prototypes_per_class : int
        Prototipos ``R`` por clase, inicializados con K-Means dentro de cada clase.
    alpha0 : float
        Tasa de aprendizaje inicial; decae linealmente ``α_t = α0·(1 − t/T)``.
    n_epochs : int
        Pasadas completas sobre el entrenamiento (orden aleatorio en cada una).
    random_state : int or None

    Attributes
    ----------
    prototypes_ : ndarray (R·K, p)
    prototype_labels_ : ndarray (R·K,)
    classes_ : ndarray (K,)
    history_ : list of float
        Exactitud de entrenamiento al final de cada época.
    """

    def __init__(self, n_prototypes_per_class: int = 3, alpha0: float = 0.1,
                 n_epochs: int = 30, random_state: int | None = None) -> None:
        self.n_prototypes_per_class = n_prototypes_per_class
        self.alpha0 = alpha0
        self.n_epochs = n_epochs
        self.random_state = random_state

    def _init_prototypes(self, X: np.ndarray, y_idx: np.ndarray) -> None:
        protos, labels = [], []
        for c in range(len(self.classes_)):
            Xc = X[y_idx == c]
            r = self.n_prototypes_per_class
            if len(Xc) <= r:
                centers = Xc.copy()
            else:
                km = KMeans(n_clusters=r, n_init=3, random_state=self.random_state)
                centers = km.fit(Xc).cluster_centers_
            protos.append(centers)
            labels.append(np.full(len(centers), c))
        self.prototypes_ = np.vstack(protos).astype(float)
        self._proto_idx = np.concatenate(labels)

    def fit(self, X, y) -> "LVQ1Classifier":
        """Inicializa y entrena los prototipos.

        Notes
        -----
        Para cada ``x_i`` se busca el prototipo más cercano ``m_c``. Si su clase
        coincide con ``y_i``: ``m_c ← m_c + α(x_i − m_c)`` (atracción); si no:
        ``m_c ← m_c − α(x_i − m_c)`` (repulsión).
        """
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        self._init_prototypes(X, y_idx)
        total, t = self.n_epochs * len(X), 0
        self.history_: list[float] = []
        for _ in range(self.n_epochs):
            for i in rng.permutation(len(X)):
                alpha = self.alpha0 * (1.0 - t / total)
                diff = X[i] - self.prototypes_
                c = int(np.argmin((diff ** 2).sum(1)))
                sign = 1.0 if self._proto_idx[c] == y_idx[i] else -1.0
                self.prototypes_[c] += sign * alpha * diff[c]
                t += 1
            self.history_.append(float(np.mean(self._nearest_label(X) == y_idx)))
        self.prototype_labels_ = self.classes_[self._proto_idx]
        self.n_features_in_ = X.shape[1]
        return self

    def _nearest_label(self, X: np.ndarray) -> np.ndarray:
        return self._proto_idx[np.argmin(_squared_euclidean(X, self.prototypes_), axis=1)]

    def predict(self, X) -> np.ndarray:
        """Clase del prototipo más cercano."""
        return self.classes_[self._nearest_label(np.asarray(X, dtype=float))]

    def predict_proba(self, X) -> np.ndarray:
        """Softmax de ``−d_c``, con ``d_c`` la distancia al prototipo más cercano de la clase c."""
        d = np.sqrt(_squared_euclidean(np.asarray(X, dtype=float), self.prototypes_))
        dc = np.column_stack([d[:, self._proto_idx == c].min(1) for c in range(len(self.classes_))])
        z = -dc - (-dc).max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


class DANNClassifier(ClassifierMixin, BaseEstimator):
    """Discriminant Adaptive Nearest Neighbor (Hastie y Tibshirani, 1996).

    Parameters
    ----------
    k : int
        Vecinos finales que votan con la métrica adaptada.
    k_m : int
        Tamaño del vecindario euclidiano usado para estimar la métrica local.
    epsilon : float
        Redondeo de la métrica: evita que el elipsoide se vuelva infinitamente largo.
    reg : float
        Cota inferior de los autovalores de ``W`` al calcular ``W^{-1/2}``.
    store_sigmas : bool
        Si es ``True`` guarda en ``last_sigmas_`` las métricas de la última predicción.

    Notes
    -----
    Para cada consulta ``x0``:

    1. ``W = Σ_c π_c W_c`` (covarianza intra-clase ponderada) y
       ``B = Σ_c π_c (x̄_c − x̄)(x̄_c − x̄)^T`` en los ``k_m`` vecinos euclidianos.
    2. ``B* = W^{-1/2} B W^{-1/2}`` y ``Σ(x0) = W^{-1/2} [B* + εI] W^{-1/2}``.
    3. ``d_i = diff_i^T Σ diff_i`` con ``diff = X_train − x0``; se vota entre los ``k`` menores.
    """

    def __init__(self, k: int = 5, k_m: int = 50, epsilon: float = 1.0,
                 reg: float = 1e-6, store_sigmas: bool = False) -> None:
        self.k = k
        self.k_m = k_m
        self.epsilon = epsilon
        self.reg = reg
        self.store_sigmas = store_sigmas

    def fit(self, X, y) -> "DANNClassifier":
        """Memoriza el entrenamiento (método perezoso)."""
        self.X_ = np.asarray(X, dtype=float)
        self.classes_, self.y_ = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = self.X_.shape[1]
        return self

    def _inv_sqrt(self, W: np.ndarray) -> np.ndarray:
        """``W^{-1/2}`` por descomposición espectral con autovalores recortados a ``≥ reg``."""
        lam, V = np.linalg.eigh(W)
        return (V / np.sqrt(np.maximum(lam, self.reg))) @ V.T

    def local_metric(self, x0: np.ndarray) -> np.ndarray:
        """Métrica elipsoidal ``Σ(x0)`` de forma ``(p, p)``."""
        n, p = self.X_.shape
        km = min(self.k_m, n)
        d0 = ((self.X_ - x0) ** 2).sum(1)
        idx = np.argpartition(d0, km - 1)[:km]
        Xn, yn = self.X_[idx], self.y_[idx]
        xbar = Xn.mean(0)
        W, B = np.zeros((p, p)), np.zeros((p, p))
        for c in np.unique(yn):
            Xc = Xn[yn == c]
            pi_c = len(Xc) / km
            dev = Xc - Xc.mean(0)
            W += pi_c * (dev.T @ dev) / len(Xc)
            m = (Xc.mean(0) - xbar)[:, None]
            B += pi_c * (m @ m.T)
        W_is = self._inv_sqrt(W)
        B_star = W_is @ B @ W_is
        return W_is @ (B_star + self.epsilon * np.eye(p)) @ W_is

    def _votes(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        k = min(self.k, len(self.X_))
        votes = np.zeros((len(X), len(self.classes_)))
        sigmas = []
        for q, x0 in enumerate(X):
            Sigma = self.local_metric(x0)
            diff = self.X_ - x0                                            # (n, p)
            d = np.einsum("ij,jk,ik->i", diff, Sigma, diff, optimize=True)  # (n,)
            nn = np.argpartition(d, k - 1)[:k]
            votes[q] = np.bincount(self.y_[nn], minlength=len(self.classes_))
            if self.store_sigmas:
                sigmas.append(Sigma)
        if self.store_sigmas:
            self.last_sigmas_ = np.array(sigmas)
        return votes

    def predict_proba(self, X) -> np.ndarray:
        """Proporción de votos por clase entre los ``k`` vecinos."""
        v = self._votes(X)
        return v / v.sum(1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        """Clase mayoritaria entre los ``k`` vecinos DANN."""
        return self.classes_[np.argmax(self._votes(X), axis=1)]


@register
class KNNModel(BaseModel):
    """k vecinos más cercanos con distancia euclidiana."""

    name = "knn"
    display_name = "k-NN"
    task = frozenset({"classification", "regression"})
    requires_scaling = True
    param_grid = {"n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"]}
    curve_param = "n_neighbors"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``KNeighbors{Classifier,Regressor}(metric='euclidean')``."""
        if self.task_ == "classification":
            return KNeighborsClassifier(metric="euclidean")
        return KNeighborsRegressor(metric="euclidean")


@register
class LVQ1Model(BaseModel):
    """Envoltorio registrado de :class:`LVQ1Classifier`."""

    name = "lvq1"
    display_name = "LVQ1"
    task = frozenset({"classification"})
    requires_scaling = True
    param_grid = {"n_prototypes_per_class": [1, 3, 5], "alpha0": [0.05, 0.1, 0.3]}
    curve_param = "n_prototypes_per_class"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``LVQ1Classifier``."""
        return LVQ1Classifier(random_state=SEED)


@register
class DANNModel(BaseModel):
    """Envoltorio registrado de :class:`DANNClassifier`."""

    name = "dann"
    display_name = "DANN"
    task = frozenset({"classification"})
    requires_scaling = True
    param_grid = {"k": [3, 5, 7], "k_m": [30, 50], "epsilon": [0.5, 1.0]}
    curve_param = "k"
    slow = True

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``DANNClassifier``."""
        return DANNClassifier()
