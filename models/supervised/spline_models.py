"""Modelos aditivos y splines: MARS (implementación propia en NumPy) y GAM.

MARS (Friedman, 1991) construye una base de productos de funciones bisagra
``h+(x) = max(0, x_j - t)`` y ``h-(x) = max(0, t - x_j)`` mediante un paso
hacia adelante voraz y un paso hacia atrás guiado por GCV.

GAM se implementa como expansión B-spline por variable (sin interacciones)
seguida de un modelo lineal penalizado, por lo que es aditivo:
``f(x) = β0 + Σ_j f_j(x_j)``.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from models.base import BaseModel
from models.registry import register

Factor = tuple[int, float, int]          # (variable, nudo, signo +1/-1)
Term = tuple[Factor, ...]                # producto de factores; () = intercepto
_DEGENERATE_TOL = 1e-8                   # norma residual relativa mínima de una columna nueva


class _HingeBasis:
    """Base MARS: lista de términos, cada uno producto de funciones bisagra.

    Parameters
    ----------
    terms : list of Term
        Términos de la base; el primero es siempre el intercepto ``()``.
    """

    def __init__(self, terms: list[Term] | None = None) -> None:
        self.terms: list[Term] = list(terms) if terms else [()]

    @staticmethod
    def hinge(x: np.ndarray, knot: float, sign: int) -> np.ndarray:
        """Evalúa ``max(0, sign·(x - knot))``."""
        return np.maximum(0.0, sign * (x - knot))

    def term_column(self, X: np.ndarray, term: Term) -> np.ndarray:
        """Columna de diseño de un término (producto de sus bisagras)."""
        col = np.ones(X.shape[0])
        for var, knot, sign in term:
            col = col * self.hinge(X[:, var], knot, sign)
        return col

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Matriz de diseño ``(n, M)`` con una columna por término."""
        return np.column_stack([self.term_column(X, t) for t in self.terms])

    def subset(self, idx: list[int]) -> "_HingeBasis":
        """Nueva base con los términos de índices ``idx``."""
        return _HingeBasis([self.terms[i] for i in idx])

    def describe(self, feature_names: list[str] | None = None) -> list[str]:
        """Notación legible de cada término, p. ej. ``max(0, x3 - 0.52)``."""
        def fname(j: int) -> str:
            return feature_names[j] if feature_names else f"x{j}"
        out = []
        for term in self.terms:
            if not term:
                out.append("1")
                continue
            parts = [f"max(0, {fname(v)} - {k:.4g})" if s > 0 else f"max(0, {k:.4g} - {fname(v)})"
                     for v, k, s in term]
            out.append(" * ".join(parts))
        return out


class _MARSCore(BaseEstimator):
    """Selección de base MARS compartida por regresión y clasificación.

    Parameters
    ----------
    max_terms : int
        Número máximo de términos (incluido el intercepto) del paso hacia adelante.
    max_degree : int
        Grado máximo de interacción de un término.
    penalty : float or None
        ``d`` en ``C(M) = M + d·(M-1)/2``. ``None`` = 3 (o 2 si ``max_degree == 1``).
    max_knots : int
        Nudos candidatos por variable (cuantiles únicos más el mínimo, que genera
        un término lineal; así entran también variables binarias).
    """

    def __init__(self, max_terms: int = 21, max_degree: int = 1,
                 penalty: float | None = None, max_knots: int = 20) -> None:
        self.max_terms = max_terms
        self.max_degree = max_degree
        self.penalty = penalty
        self.max_knots = max_knots

    # ----------------------------------------------------------------- utilidades
    def _d(self) -> float:
        if self.penalty is not None:
            return float(self.penalty)
        return 2.0 if self.max_degree == 1 else 3.0

    def _candidate_knots(self, X: np.ndarray) -> list[np.ndarray]:
        qs = np.linspace(0, 1, self.max_knots + 2)[1:-1]
        knots = []
        for j in range(X.shape[1]):
            col = X[:, j]
            t = np.unique(np.r_[col.min(), np.quantile(col, qs)])   # el mínimo da un término lineal
            knots.append(t[t < col.max()])
        return knots

    @staticmethod
    def _rss(B: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray]:
        coef, *_ = np.linalg.lstsq(B, Y, rcond=None)
        resid = Y - B @ coef
        return float(np.sum(resid ** 2)), coef

    def _gcv(self, rss: float, n: int, m: int) -> float:
        c = m + self._d() * (m - 1) / 2.0
        denom = (1.0 - c / n) ** 2
        return np.inf if c >= n else (rss / n) / denom

    # ------------------------------------------------------------ paso adelante
    @staticmethod
    def _pair_gain(Q: np.ndarray, R: np.ndarray, parent: np.ndarray,
                   x: np.ndarray, knots: np.ndarray) -> np.ndarray:
        """Reducción de RSS al agregar el par (h+, h-) para cada nudo.

        Notes
        -----
        Se ortogonalizan las columnas candidatas respecto de la base actual
        (``Q`` ortonormal) y la ganancia es ``z^T G^{-1} z`` con ``G`` la Gram
        2×2 de las columnas ortogonalizadas y ``z`` sus proyecciones sobre el
        residuo ``R``; se suma sobre las columnas de ``R`` (caso multisalida).
        Si una de las dos bisagras es degenerada (nula o colineal con la base)
        se usa la ganancia de la columna individual ``z_j² / G_jj``.
        """
        Hp = parent[:, None] * np.maximum(0.0, x[:, None] - knots[None, :])   # (n, K)
        Hm = parent[:, None] * np.maximum(0.0, knots[None, :] - x[:, None])   # (n, K)
        A = Hp - Q @ (Q.T @ Hp)
        Bm = Hm - Q @ (Q.T @ Hm)
        a, b, c = (A * A).sum(0), (A * Bm).sum(0), (Bm * Bm).sum(0)       # (K,)
        u, v = A.T @ R, Bm.T @ R                                           # (K, m)
        ok_a = a > _DEGENERATE_TOL * np.maximum((Hp * Hp).sum(0), 1e-300)
        ok_c = c > _DEGENERATE_TOL * np.maximum((Hm * Hm).sum(0), 1e-300)
        single_a = np.where(ok_a, (u ** 2).sum(1) / np.where(ok_a, a, 1.0), 0.0)
        single_c = np.where(ok_c, (v ** 2).sum(1) / np.where(ok_c, c, 1.0), 0.0)
        det = a * c - b ** 2
        pair_ok = ok_a & ok_c & (det > 1e-8 * a * c)
        num = (c[:, None] * u ** 2 - 2 * b[:, None] * u * v + a[:, None] * v ** 2).sum(1)
        pair = np.where(pair_ok, num / np.where(pair_ok, det, 1.0), 0.0)
        return np.maximum(pair, np.maximum(single_a, single_c))

    def _best_candidate(self, X, Q, R, cols, terms, knots):
        best = (0.0, None)
        for ti, term in enumerate(terms):
            if len(term) >= self.max_degree:
                continue
            used = {f[0] for f in term}
            for j in range(X.shape[1]):
                if j in used or knots[j].size == 0:
                    continue
                gains = self._pair_gain(Q, R, cols[ti], X[:, j], knots[j])
                k = int(np.argmax(gains))
                if gains[k] > best[0]:
                    best = (float(gains[k]), (ti, j, float(knots[j][k])))
        return best

    def _forward(self, X: np.ndarray, Y: np.ndarray) -> _HingeBasis:
        basis = _HingeBasis()
        knots = self._candidate_knots(X)
        cols = [np.ones(X.shape[0])]
        rss, _ = self._rss(np.column_stack(cols), Y)
        while len(basis.terms) < self.max_terms:
            Q, _ = np.linalg.qr(np.column_stack(cols))
            R = Y - Q @ (Q.T @ Y)
            gain, choice = self._best_candidate(X, Q, R, cols, basis.terms, knots)
            if choice is None or gain / max(rss, 1e-300) < 1e-4:
                break
            ti, j, t = choice
            added = False
            for sign in (1, -1):
                term = basis.terms[ti] + ((j, t, sign),)
                col = basis.term_column(X, term)
                resid = col - Q @ (Q.T @ col)
                if resid @ resid > _DEGENERATE_TOL * max(col @ col, 1e-300):  # omite bisagras degeneradas
                    basis.terms.append(term)
                    cols.append(col)
                    added = True
            if not added:
                break
            rss -= gain
        return basis

    # -------------------------------------------------------------- paso atrás
    def _backward(self, X: np.ndarray, Y: np.ndarray, basis: _HingeBasis) -> tuple[_HingeBasis, float]:
        B = basis.transform(X)
        n = X.shape[0]
        active = list(range(B.shape[1]))
        rss, _ = self._rss(B, Y)
        best_idx, best_gcv = list(active), self._gcv(rss, n, len(active))
        while len(active) > 1:
            trials = []
            for i in active[1:]:                       # nunca se elimina el intercepto
                idx = [a for a in active if a != i]
                trials.append((self._gcv(self._rss(B[:, idx], Y)[0], n, len(idx)), idx))
            gcv, active = min(trials, key=lambda t: t[0])
            if gcv < best_gcv:
                best_gcv, best_idx = gcv, list(active)
        return basis.subset(best_idx), best_gcv

    def _select_basis(self, X: np.ndarray, Y: np.ndarray) -> None:
        basis = self._forward(X, Y)
        self.basis_, self.gcv_ = self._backward(X, Y, basis)
        self.n_terms_ = len(self.basis_.terms)
        self.n_features_in_ = X.shape[1]

    def summary(self, feature_names: list[str] | None = None) -> str:
        """Lista los términos seleccionados en notación legible."""
        return "\n".join(f"[{i}] {t}" for i, t in enumerate(self.basis_.describe(feature_names)))


class MARSRegressor(RegressorMixin, _MARSCore):
    """MARS para respuesta continua.

    Attributes
    ----------
    basis_ : _HingeBasis
        Base seleccionada tras el paso hacia atrás.
    coef_ : ndarray de forma (n_terms_,)
        Coeficientes por mínimos cuadrados sobre la base.
    gcv_ : float
        GCV del subconjunto seleccionado.
    n_terms_ : int
    """

    def fit(self, X, y) -> "MARSRegressor":
        """Ajusta la base y los coeficientes."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self._select_basis(X, y[:, None])
        _, coef = self._rss(self.basis_.transform(X), y)
        self.coef_ = coef
        return self

    def predict(self, X) -> np.ndarray:
        """Predicción ``B(X) @ coef_``."""
        return self.basis_.transform(np.asarray(X, dtype=float)) @ self.coef_


class MARSClassifier(ClassifierMixin, _MARSCore):
    """MARS para clasificación.

    La base se selecciona usando como respuesta la matriz one-hot de ``y``
    (RSS sumado sobre columnas) y luego se ajusta una regresión logística
    sobre la base seleccionada, lo que entrega ``predict_proba``.
    """

    def fit(self, X, y) -> "MARSClassifier":
        """Selecciona la base y ajusta la logística."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        Y = np.eye(len(self.classes_))[y_idx]
        self._select_basis(X, Y)
        self.logit_ = LogisticRegression(max_iter=5000)
        self.logit_.fit(self._design(X), y_idx)
        self.coef_ = self.logit_.coef_
        return self

    def _design(self, X: np.ndarray) -> np.ndarray:
        B = self.basis_.transform(X)[:, 1:]
        return B if B.shape[1] else np.zeros((X.shape[0], 1))

    def predict_proba(self, X) -> np.ndarray:
        """Probabilidades por clase (orden de ``classes_``)."""
        return self.logit_.predict_proba(self._design(np.asarray(X, dtype=float)))

    def predict(self, X) -> np.ndarray:
        """Clase de máxima probabilidad."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _GAMBase(BaseEstimator):
    """Expansión aditiva B-spline por variable + modelo lineal penalizado.

    Parameters
    ----------
    n_knots : int
        Nudos por variable (ubicados en cuantiles).
    alpha : float
        Intensidad de la penalización sobre los coeficientes de los splines.

    Notes
    -----
    Las variables con menos de ``n_knots`` cuantiles distintos (p. ej. dummies
    one-hot) entran linealmente; el modelo sigue siendo aditivo.
    """

    def __init__(self, n_knots: int = 5, alpha: float = 1.0) -> None:
        self.n_knots = n_knots
        self.alpha = alpha

    def _spline_columns(self, X: np.ndarray) -> list[int]:
        qs = np.linspace(0, 1, self.n_knots)
        return [j for j in range(X.shape[1])
                if np.unique(np.quantile(X[:, j], qs)).size == self.n_knots]

    def _expansion(self, X: np.ndarray) -> ColumnTransformer:
        spline_cols = self._spline_columns(X)
        linear_cols = [j for j in range(X.shape[1]) if j not in spline_cols]
        spline = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                   extrapolation="linear")
        return ColumnTransformer([("spline", spline, spline_cols),
                                  ("linear", "passthrough", linear_cols)])

    def _fit_pipeline(self, X, y, final) -> None:
        X = np.asarray(X, dtype=float)
        self.pipeline_ = Pipeline([("basis", self._expansion(X)), ("linear", final)])
        self.pipeline_.fit(X, y)
        self.n_features_in_ = X.shape[1]


class GAMRegressor(RegressorMixin, _GAMBase):
    """GAM gaussiano: splines cúbicos por variable + Ridge(alpha)."""

    def fit(self, X, y) -> "GAMRegressor":
        """Ajusta la expansión y el Ridge."""
        self._fit_pipeline(X, np.asarray(y, dtype=float), Ridge(alpha=self.alpha))
        return self

    def predict(self, X) -> np.ndarray:
        """Predicción aditiva."""
        return self.pipeline_.predict(np.asarray(X, dtype=float))


class GAMClassifier(ClassifierMixin, _GAMBase):
    """GAM logístico penalizado: splines cúbicos + LogisticRegression(C=1/alpha)."""

    def fit(self, X, y) -> "GAMClassifier":
        """Ajusta la expansión y la logística."""
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self._fit_pipeline(X, y, LogisticRegression(C=1.0 / self.alpha, max_iter=5000))
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probabilidades por clase."""
        return self.pipeline_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X) -> np.ndarray:
        """Clase de máxima probabilidad."""
        return self.pipeline_.predict(np.asarray(X, dtype=float))


@register
class MARSModel(BaseModel):
    """Envoltorio registrado de MARS (clasificación y regresión)."""

    name = "mars"
    display_name = "MARS"
    task = frozenset({"classification", "regression"})
    requires_scaling = False
    param_grid = {"max_terms": [11, 21], "max_degree": [1, 2]}
    curve_param = "max_terms"
    slow = True

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``MARSClassifier`` o ``MARSRegressor``."""
        return MARSClassifier() if self.task_ == "classification" else MARSRegressor()


@register
class GAMModel(BaseModel):
    """Envoltorio registrado de GAM (clasificación y regresión)."""

    name = "gam"
    display_name = "GAM"
    task = frozenset({"classification", "regression"})
    requires_scaling = True
    param_grid = {"n_knots": [5, 8], "alpha": [0.1, 1, 10]}
    curve_param = "alpha"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``GAMClassifier`` o ``GAMRegressor``."""
        return GAMClassifier() if self.task_ == "classification" else GAMRegressor()
