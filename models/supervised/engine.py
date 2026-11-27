"""Motor de aprendizaje supervisado.

Para cada modelo registrado compatible con la tarea construye
``Pipeline([('prep', Preprocessor.build(requires_scaling)), ('model', estimador)])``
y ejecuta ``GridSearchCV`` con validación cruzada (estratificada en
clasificación) sobre ``X_train``. Luego evalúa en ``X_test`` y calcula curvas
de aprendizaje, de validación, importancias y la superficie de decisión.
Un modelo que falla no detiene la corrida.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold, learning_curve,
                                     train_test_split, validation_curve)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config
from core.dtypes import is_categorical_series
from core.preprocessor import Preprocessor
from core.schemas import CurveData, DatasetBundle, DecisionSurface, ModelResult, RunConfig
from models.registry import MODEL_REGISTRY, get_models

logger = logging.getLogger(__name__)

LOG_SCALE_PARAMS = {"C", "alpha"}


def seed_estimator(est: BaseEstimator, seed: int) -> BaseEstimator:
    """Propaga la semilla a todo parámetro ``*random_state`` del estimador."""
    keys = {k: seed for k in est.get_params(deep=True) if k.endswith("random_state")}
    if keys:
        est.set_params(**keys)
    return est


class SupervisedEngine:
    """Orquesta la búsqueda de hiperparámetros y la evaluación de modelos supervisados.

    Parameters
    ----------
    cfg : RunConfig
        Configuración de la corrida (test_size, cv_folds, modelos, semilla).

    Attributes
    ----------
    failures_ : dict
        Modelo -> mensaje de error de los modelos que fallaron.
    notes_ : list of str
        Avisos (submuestreo, reducción de folds) para el resumen.
    """

    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        self.failures_: dict[str, str] = {}
        self.notes_: list[str] = []

    # ------------------------------------------------------------------ datos
    def _split(self, bundle: DatasetBundle):
        X = bundle.df[bundle.feature_names]
        y_s = bundle.df[bundle.target]
        y = y_s.to_numpy()
        self.is_clf = bundle.task == "classification"
        self.class_names = None
        if self.is_clf:
            le = LabelEncoder()
            y = le.fit_transform(y_s.astype(str).to_numpy() if is_categorical_series(y_s) else y)
            self.class_names = [str(c) for c in le.classes_]
        else:
            y = y.astype(float)
        return train_test_split(X, y, test_size=self.cfg.test_size, random_state=self.cfg.seed,
                                stratify=y if self.is_clf else None)

    def _cv(self, y_train: np.ndarray):
        n_splits = self.cfg.cv_folds
        if self.is_clf:
            min_count = int(np.bincount(y_train).min())
            if min_count < n_splits:
                n_splits = max(2, min_count)
                self._note(f"La clase minoritaria tiene {min_count} obs.; CV reducida a {n_splits} folds.")
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.cfg.seed)
        return KFold(n_splits=n_splits, shuffle=True, random_state=self.cfg.seed)

    def _note(self, msg: str) -> None:
        logger.warning(msg)
        self.notes_.append(msg)

    def _subsample(self, M, X, y):
        if not M.slow or len(X) <= config.SLOW_MODEL_MAX_ROWS:
            return X, y
        Xs, _, ys, _ = train_test_split(X, y, train_size=config.SLOW_MODEL_MAX_ROWS,
                                        random_state=self.cfg.seed,
                                        stratify=y if self.is_clf else None)
        self._note(f"{M.display_name}: búsqueda en grilla y curvas sobre una submuestra "
                   f"{'estratificada ' if self.is_clf else ''}de {config.SLOW_MODEL_MAX_ROWS} filas "
                   f"(n_train = {len(X)}).")
        return Xs, ys

    # --------------------------------------------------------------- ejecución
    def run(self, bundle: DatasetBundle) -> tuple[list[ModelResult], dict[str, Pipeline]]:
        """Entrena y evalúa todos los modelos compatibles.

        Parameters
        ----------
        bundle : DatasetBundle
            Datos con target y tarea de clasificación o regresión.

        Returns
        -------
        results : list of ModelResult
            Ordenados por puntaje medio de CV (mejor primero).
        pipelines : dict
            Nombre de modelo -> pipeline ajustado sobre ``X_train``.
        """
        X_train, X_test, y_train, y_test = self._split(bundle)
        self.prep = Preprocessor(bundle.numeric_features, bundle.categorical_features)
        cv = self._cv(y_train)
        self.scoring = "f1_macro" if self.is_clf else "neg_root_mean_squared_error"
        results, pipes = [], {}
        for M in get_models(bundle.task, self.cfg.models):
            logger.info("Entrenando %s ...", M.display_name)
            try:
                res, pipe = self._run_model(M, bundle.task, X_train, X_test, y_train, y_test, cv)
            except Exception as exc:  # un modelo que falla no detiene la corrida
                logger.exception("El modelo %s falló", M.name)
                self.failures_[M.name] = f"{type(exc).__name__}: {exc}"
                continue
            results.append(res)
            pipes[M.name] = pipe
        results.sort(key=lambda r: -self._cv_goodness(r))
        if self.is_clf and results:
            self._attach_surface(results[0], pipes[results[0].name], X_train, X_test, y_test)
        return results, pipes

    def _cv_goodness(self, r: ModelResult) -> float:
        mean = float(np.mean(r.cv_scores))
        return mean if self.is_clf else -mean

    def _run_model(self, M, task, X_train, X_test, y_train, y_test, cv):
        model = M(task)
        est = seed_estimator(model.build_estimator(), self.cfg.seed)
        pipe = Pipeline([("prep", self.prep.build(M.requires_scaling)), ("model", est)])
        grid_params = {f"model__{k}": v for k, v in M.param_grid.items()}
        Xs, ys = self._subsample(M, X_train, y_train)
        search = GridSearchCV(pipe, grid_params or {}, cv=cv, scoring=self.scoring,
                              n_jobs=-1, error_score="raise")
        t0 = time.perf_counter()
        search.fit(Xs, ys)
        best = clone(search.best_estimator_).fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        model.estimator_ = best.named_steps["model"]
        names = Preprocessor.feature_names(best.named_steps["prep"])
        res = ModelResult(
            name=M.name, display_name=M.display_name, task=task, y_true=np.asarray(y_test),
            y_pred=np.asarray(best.predict(X_test)), y_score=self._scores(best, X_test),
            class_names=self.class_names, best_params=best_params,
            cv_scores=self._cv_scores(search), cv_metric="f1_macro" if self.is_clf else "rmse",
            fit_seconds=fit_seconds, feature_importances=model.feature_importances(names),
        )
        res.learning_curve = self._safe(self._learning_curve, search.best_estimator_, Xs, ys, cv)
        res.validation_curve = self._safe(self._validation_curve, M, search, Xs, ys, cv)
        return res, best

    def _safe(self, fn, *args) -> Any:
        try:
            return fn(*args)
        except Exception as exc:  # las curvas son opcionales
            self._note(f"No se pudo calcular {fn.__name__.strip('_')}: {exc}")
            return None

    def _scores(self, pipe: Pipeline, X) -> np.ndarray | None:
        if not self.is_clf or not hasattr(pipe, "predict_proba"):
            return None
        try:
            return np.asarray(pipe.predict_proba(X))
        except (AttributeError, NotImplementedError):
            return None

    def _cv_scores(self, search: GridSearchCV) -> np.ndarray:
        i = search.best_index_
        n = search.n_splits_
        vals = np.array([search.cv_results_[f"split{k}_test_score"][i] for k in range(n)])
        return vals if self.is_clf else -vals

    def _to_error(self, scores: np.ndarray) -> np.ndarray:
        return 1.0 - scores if self.is_clf else -scores

    @property
    def _error_label(self) -> str:
        return "Error (1 − F1 macro)" if self.is_clf else "RMSE"

    # ------------------------------------------------------------------ curvas
    def _learning_curve(self, est, X, y, cv) -> CurveData:
        sizes, tr, va = learning_curve(
            clone(est), X, y, cv=cv, scoring=self.scoring, n_jobs=-1, shuffle=True,
            random_state=self.cfg.seed,
            train_sizes=np.linspace(0.1, 1.0, config.LEARNING_CURVE_POINTS))
        tr, va = self._to_error(tr), self._to_error(va)
        return CurveData(x=sizes, train_mean=tr.mean(1), train_std=tr.std(1), val_mean=va.mean(1),
                         val_std=va.std(1), x_label="Tamaño de entrenamiento (n)",
                         y_label=self._error_label)

    def _validation_curve(self, M, search, X, y, cv) -> CurveData | None:
        p = M.curve_param
        if p is None or p not in M.param_grid:
            return None
        values = list(M.param_grid[p])
        finite = [v for v in values if v is not None]
        surrogate = 2 * max(finite) if finite else config.NONE_PARAM_SURROGATE
        note = f"None (sin límite) se grafica como {surrogate:g}" if None in values else ""
        tr, va = validation_curve(clone(search.best_estimator_), X, y, param_name=f"model__{p}",
                                  param_range=values, cv=cv, scoring=self.scoring, n_jobs=-1)
        x = np.array([surrogate if v is None else v for v in values], dtype=float)
        best = search.best_params_[f"model__{p}"]
        tr, va = self._to_error(tr), self._to_error(va)
        order = np.argsort(x)
        return CurveData(x=x[order], train_mean=tr.mean(1)[order], train_std=tr.std(1)[order],
                         val_mean=va.mean(1)[order], val_std=va.std(1)[order], x_label=p,
                         y_label=self._error_label, log_x=p in LOG_SCALE_PARAMS,
                         best_x=float(surrogate if best is None else best), note=note)

    # ------------------------------------------------------ superficie de decisión
    def _attach_surface(self, res: ModelResult, pipe: Pipeline, X_train, X_test, y_test) -> None:
        try:
            res.decision_surface = self.decision_surface(pipe, X_train, X_test, y_test,
                                                         slow=MODEL_REGISTRY[res.name].slow)
        except Exception as exc:
            self._note(f"No se pudo calcular la superficie de decisión de {res.display_name}: {exc}")

    @staticmethod
    def decision_surface(pipe: Pipeline, X_train, X_test, y_test, slow: bool = False) -> DecisionSurface | None:
        """Sección 2D de la frontera de decisión en el plano PCA 1-2.

        Notes
        -----
        Se ajusta PCA(2) sobre ``X_train`` transformado y estandarizado; la grilla del plano
        se lleva al espacio original con ``pca.inverse_transform`` y se
        clasifica con el modelo. Es una sección 2D, no una proyección exacta.
        """
        prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
        Xt = np.asarray(prep.transform(X_train), dtype=float)
        if Xt.shape[1] < 2:
            return None
        # PCA sobre variables estandarizadas: en modelos sin escalado una variable en
        # cientos (p. ej. colesterol) dominaría el plano.
        proj = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(Xt)
        pca = proj.named_steps["pca"]
        Z = proj.transform(np.asarray(prep.transform(X_test), dtype=float))
        Zt = proj.transform(Xt)
        size = 80 if slow else config.DECISION_GRID_SIZE
        lo, hi = Zt.min(0), Zt.max(0)
        pad = 0.05 * (hi - lo)
        xx, yy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], size),
                             np.linspace(lo[1] - pad[1], hi[1] + pad[1], size))
        grid = proj.inverse_transform(np.c_[xx.ravel(), yy.ravel()])
        zz = np.asarray(model.predict(grid)).reshape(xx.shape)
        ev = pca.explained_variance_ratio_
        return DecisionSurface(xx=xx, yy=yy, zz=zz, X_2d=Z, y=np.asarray(y_test),
                               explained_variance=(float(ev[0]), float(ev[1])))
