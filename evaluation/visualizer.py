"""Visualización en alta definición (≥ 300 DPI, PNG + PDF).

Recibe arrays y dataclasses ya calculados (``EDAReport``, ``ModelResult``,
``ClusteringResult``); no lee datos ni entrena modelos. Todo gráfico se guarda
mediante :meth:`Visualizer._save`, único punto de guardado.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import auc, precision_recall_curve, roc_curve  # noqa: E402
from sklearn.preprocessing import label_binarize  # noqa: E402

import config  # noqa: E402
from core.schemas import ClusteringResult, CurveData, EDAReport, ModelResult  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlotStyle:
    """Parámetros estéticos comunes a todas las figuras."""

    dpi: int = config.DPI
    formats: tuple[str, ...] = config.FIG_FORMATS
    context: str = "paper"
    palette: str = "colorblind"
    font_scale: float = 1.1
    figsize: tuple[float, float] = (7.0, 5.0)


class Visualizer:
    """Genera y guarda todas las figuras del framework.

    Parameters
    ----------
    output_dir : Path
        Carpeta de la corrida (``reports/<dataset>_<timestamp>/``).
    style : PlotStyle
    """

    def __init__(self, output_dir: Path, style: PlotStyle = PlotStyle()) -> None:
        self.output_dir = Path(output_dir)
        self.style = style
        sns.set_theme(context=style.context, style="whitegrid", palette=style.palette,
                      font_scale=style.font_scale, rc={"grid.alpha": 0.35, "axes.titleweight": "bold"})
        self.colors = sns.color_palette(style.palette, 10)
        self.saved: list[Path] = []

    # ------------------------------------------------------------- utilidades
    def _save(self, fig: plt.Figure, relpath: str) -> list[Path]:
        """Guarda ``fig`` en todos los formatos a ``style.dpi`` y la cierra."""
        out = []
        base = self.output_dir / relpath
        base.parent.mkdir(parents=True, exist_ok=True)
        for fmt in self.style.formats:
            path = base.with_suffix(f".{fmt}")
            fig.savefig(path, dpi=self.style.dpi, bbox_inches="tight")
            out.append(path)
        plt.close(fig)
        self.saved.extend(out)
        return out

    def _fig(self, figsize: tuple[float, float] | None = None, **kw):
        return plt.subplots(figsize=figsize or self.style.figsize, **kw)

    @staticmethod
    def _top_vars(mat: pd.DataFrame, variances: pd.Series | None) -> pd.DataFrame:
        if mat.shape[0] <= config.MAX_HEATMAP_VARS:
            return mat
        keep = (variances if variances is not None else mat.abs().sum()).sort_values(
            ascending=False).index[:config.MAX_HEATMAP_VARS]
        return mat.loc[keep, keep]

    def _heatmap(self, mat: pd.DataFrame, title: str, relpath: str, corr: bool,
                 variances: pd.Series | None = None) -> None:
        if mat.empty or mat.shape[0] < 2:
            return
        mat = self._top_vars(mat, variances)
        n = mat.shape[0]
        annot = n <= config.ANNOTATE_MAX_VARS
        size = max(6.0, 0.55 * n + 2)
        fig, ax = self._fig((size, size * 0.85))
        mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
        kw = dict(vmin=-1, vmax=1) if corr else dict(robust=True)
        sns.heatmap(mat, mask=mask, cmap="RdBu_r", center=0, annot=annot, fmt=".2f" if corr else ".2g",
                    annot_kws={"size": 7}, square=True, linewidths=0.5, cbar_kws={"shrink": 0.75}, ax=ax, **kw)
        ax.set_title(title + ("" if annot else f" (top {n} por varianza, sin anotar)"))
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)
        plt.setp(ax.get_xticklabels(), ha="right")
        self._save(fig, relpath)

    # ------------------------------------------------------------------- EDA
    def plot_eda(self, report: EDAReport) -> None:
        """Faltantes, covarianza, Pearson, Spearman, distribuciones, boxplots, pares, VIF y target."""
        var = report.numeric_data.var() if report.numeric_data is not None else None
        self._plot_missing(report)
        cov = report.covariance
        self._heatmap(cov, "Matriz de covarianza (escala original)", "eda/covariance", False, var)
        self._heatmap(report.pearson, "Correlación de Pearson", "eda/pearson", True, var)
        self._heatmap(report.spearman, "Correlación de Spearman", "eda/spearman", True, var)
        if report.numeric_data is not None and not report.numeric_data.empty:
            self._plot_distributions(report)
            self._plot_boxplots(report)
        self._plot_high_corr_pairs(report)
        self._plot_vif(report)
        self._plot_target(report)

    def _plot_missing(self, report: EDAReport) -> None:
        miss = report.missing
        fig, ax = self._fig((7, max(3, 0.28 * len(miss) + 1)))
        ax.barh(miss.index.astype(str)[::-1], miss["pct_missing"][::-1], color=self.colors[0])
        ax.set_xlabel("Valores faltantes (%)")
        ax.set_ylabel("Variable")
        total = int(miss["n_missing"].sum())
        ax.set_title(f"Valores faltantes por variable (total: {total})")
        ax.set_xlim(0, max(5, miss["pct_missing"].max() * 1.15))
        self._save(fig, "eda/missing")

    @staticmethod
    def _grid(n: int, ncols: int = 4) -> tuple[int, int]:
        ncols = min(ncols, n)
        return int(np.ceil(n / ncols)), ncols

    def _plot_distributions(self, report: EDAReport) -> None:
        data = report.numeric_data
        cols = list(data.columns)[:config.MAX_HEATMAP_VARS]
        nrows, ncols = self._grid(len(cols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.7 * nrows), squeeze=False)
        for ax, c in zip(axes.ravel(), cols):
            s = data[c].dropna()
            sns.histplot(s, kde=s.nunique() > 2, ax=ax, color=self.colors[0], edgecolor="white")
            sk = report.skewness.get(c, 0.0)
            flag = " (asimétrica)" if abs(sk) > config.SKEW_THRESHOLD else ""
            ax.set_title(f"{c}\nasimetría = {sk:.2f}{flag}", fontsize=9)
            ax.set_xlabel("")
            ax.set_ylabel("Frecuencia", fontsize=8)
        for ax in axes.ravel()[len(cols):]:
            ax.axis("off")
        fig.suptitle("Distribuciones univariadas (histograma + KDE)", fontweight="bold")
        fig.tight_layout()
        self._save(fig, "eda/distributions")

    def _plot_boxplots(self, report: EDAReport) -> None:
        data = report.numeric_data
        cols = list(data.columns)[:config.MAX_HEATMAP_VARS]
        nrows, ncols = self._grid(len(cols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
        for ax, c in zip(axes.ravel(), cols):
            sns.boxplot(x=data[c].dropna(), ax=ax, color=self.colors[0], fliersize=2)
            row = report.outliers_iqr.loc[c]
            ax.set_title(f"{c}\noutliers IQR: {int(row['n_outliers'])} ({row['pct']:.1f}%)", fontsize=9)
            ax.set_xlabel("")
        for ax in axes.ravel()[len(cols):]:
            ax.axis("off")
        fig.suptitle("Boxplots con criterio de Tukey (1,5·IQR)", fontweight="bold")
        fig.tight_layout()
        self._save(fig, "eda/boxplots_iqr")

    def _plot_high_corr_pairs(self, report: EDAReport) -> None:
        pairs = report.high_corr_pairs[:6]
        data = report.numeric_data
        fig_w = max(1, len(pairs))
        if not pairs or data is None:
            fig, ax = self._fig((6, 2.5))
            ax.axis("off")
            ax.text(0.5, 0.5, f"Sin pares con |r| > {config.HIGH_CORR_THRESHOLD}",
                    ha="center", va="center", fontsize=12)
            ax.set_title("Pares con alta multicolinealidad")
            self._save(fig, "eda/high_corr_pairs")
            return
        nrows, ncols = self._grid(fig_w, 3)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
        for ax, (a, b, r, method) in zip(axes.ravel(), pairs):
            sample = data[[a, b]].dropna()
            sample = sample.sample(min(len(sample), 3000), random_state=config.SEED)
            ax.scatter(sample[a], sample[b], s=8, alpha=0.5, color=self.colors[0])
            ax.set_xlabel(a)
            ax.set_ylabel(b)
            ax.set_title(f"r = {r:.3f} ({method})", fontsize=10)
        for ax in axes.ravel()[len(pairs):]:
            ax.axis("off")
        fig.suptitle(f"Pares con |r| > {config.HIGH_CORR_THRESHOLD}", fontweight="bold")
        fig.tight_layout()
        self._save(fig, "eda/high_corr_pairs")

    def _plot_vif(self, report: EDAReport) -> None:
        vif = report.vif
        if vif.empty:
            return
        vif = vif.clip(upper=1e3).sort_values()
        fig, ax = self._fig((7, max(3, 0.28 * len(vif) + 1)))
        colors = [self.colors[3] if v > config.VIF_THRESHOLD else self.colors[0] for v in vif]
        ax.barh(vif.index.astype(str), vif.values, color=colors)
        ax.axvline(config.VIF_THRESHOLD, color="black", ls="--", lw=1,
                   label=f"Umbral VIF = {config.VIF_THRESHOLD:g}")
        ax.set_xscale("log")
        ax.set_xlabel("VIF (escala log; recortado en 1000)")
        ax.set_ylabel("Variable")
        ax.set_title("Factor de inflación de varianza")
        ax.legend(loc="lower right")
        self._save(fig, "eda/vif")

    def _plot_target(self, report: EDAReport) -> None:
        if report.target_values is None:
            return
        fig, ax = self._fig()
        if report.target_is_continuous:
            sns.histplot(report.target_values, kde=True, ax=ax, color=self.colors[0], edgecolor="white")
            ax.set_ylabel("Frecuencia")
        else:
            counts = report.target_distribution
            ax.bar(counts.index.astype(str), counts.values, color=self.colors[0])
            for i, v in enumerate(counts.values):
                ax.annotate(f"{v} ({100 * v / counts.sum():.1f}%)", (i, v), ha="center",
                            va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
            ax.set_ylabel("Observaciones")
        ax.set_xlabel(report.target_name)
        ax.set_title(f"Distribución del target '{report.target_name}'")
        self._save(fig, "eda/target")

    # ---------------------------------------------------------- clasificación
    def plot_model(self, res: ModelResult) -> None:
        """Todas las figuras individuales de un modelo supervisado."""
        d = f"supervised/{res.name}"
        if res.task == "classification":
            self.plot_confusion_matrix(res, d)
            if res.y_score is not None:
                self.plot_roc(res, d)
                self.plot_pr(res, d)
            if res.decision_surface is not None:
                self.plot_decision_surface(res, d)
        else:
            self.plot_pred_vs_true(res, d)
            self.plot_residuals(res, d)
        if res.learning_curve is not None:
            self._plot_curve(res.learning_curve, f"Curva de aprendizaje — {res.display_name}",
                             f"{d}/learning_curve")
        if res.validation_curve is not None:
            self._plot_curve(res.validation_curve, f"Curva de validación — {res.display_name}",
                             f"{d}/validation_curve")
        if res.feature_importances is not None:
            self.plot_feature_importance(res, d)

    def plot_confusion_matrix(self, res: ModelResult, d: str) -> None:
        """Matriz normalizada por fila con % y conteo absoluto por celda."""
        cm = np.array(res.metrics["confusion_matrix"])
        cmn = np.array(res.metrics["confusion_matrix_normalized"])
        labels = np.array([[f"{100 * p:.1f}%\n({c})" for p, c in zip(rp, rc)] for rp, rc in zip(cmn, cm)])
        n = len(cm)
        fig, ax = self._fig((max(5, 1.2 * n + 2.5), max(4, 1.1 * n + 1.5)))
        sns.heatmap(cmn, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, square=True,
                    xticklabels=res.class_names, yticklabels=res.class_names, linewidths=0.5,
                    cbar_kws={"label": "Proporción de la clase real"}, ax=ax)
        ax.set_xlabel("Clase predicha")
        ax.set_ylabel("Clase real")
        ax.set_title(f"Matriz de confusión normalizada — {res.display_name}")
        if max(len(c) for c in res.class_names) > 4:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        else:
            plt.setp(ax.get_xticklabels(), rotation=0)
        plt.setp(ax.get_yticklabels(), rotation=0)
        self._save(fig, f"{d}/confusion_matrix")

    @staticmethod
    def _binarized(res: ModelResult) -> np.ndarray:
        k = len(res.class_names)
        Y = label_binarize(res.y_true, classes=np.arange(k))
        return np.column_stack([1 - Y[:, 0], Y[:, 0]]) if k == 2 else Y

    def _roc_macro(self, res: ModelResult) -> tuple[np.ndarray, np.ndarray, float]:
        """Curva ROC macro (promedio vertical de las curvas OvR)."""
        Y = self._binarized(res)
        grid = np.linspace(0, 1, 201)
        tprs = []
        for c in range(Y.shape[1]):
            if Y[:, c].any() and not Y[:, c].all():
                fpr, tpr, _ = roc_curve(Y[:, c], res.y_score[:, c])
                tprs.append(np.interp(grid, fpr, tpr))
        mean = np.mean(tprs, axis=0)
        mean[0] = 0.0
        return grid, mean, auc(grid, mean)

    def plot_roc(self, res: ModelResult, d: str) -> None:
        """ROC por clase (OvR) + macro, AUC en la leyenda y diagonal de referencia."""
        Y = self._binarized(res)
        fig, ax = self._fig((6.5, 6))
        classes = range(1, 2) if Y.shape[1] == 2 else range(Y.shape[1])
        for i, c in enumerate(classes):
            if not Y[:, c].any() or Y[:, c].all():
                continue
            fpr, tpr, _ = roc_curve(Y[:, c], res.y_score[:, c])
            fpr, tpr = np.r_[0.0, fpr], np.r_[0.0, tpr]
            ax.plot(fpr, tpr, lw=2, color=self.colors[i % 10],
                    label=f"{res.class_names[c]} (AUC = {auc(fpr, tpr):.3f})")
        if Y.shape[1] > 2:
            g, m, a = self._roc_macro(res)
            ax.plot(g, m, lw=2.5, ls="--", color="black", label=f"Macro OvR (AUC = {a:.3f})")
        ax.plot([0, 1], [0, 1], ls=":", color="gray", lw=1, label="Azar")
        self._finish_unit_axes(ax, "Tasa de falsos positivos (FPR)", "Tasa de verdaderos positivos (TPR)",
                               f"Curva ROC — {res.display_name}", "lower right")
        self._save(fig, f"{d}/roc")

    def plot_pr(self, res: ModelResult, d: str) -> None:
        """Precision-Recall por clase con AP y línea base de prevalencia."""
        Y = self._binarized(res)
        fig, ax = self._fig((6.5, 6))
        classes = range(1, 2) if Y.shape[1] == 2 else range(Y.shape[1])
        for i, c in enumerate(classes):
            if not Y[:, c].any():
                continue
            p, r, _ = precision_recall_curve(Y[:, c], res.y_score[:, c])
            ap = res.metrics.get("average_precision", {}).get(res.class_names[c], float("nan"))
            color = self.colors[i % 10]
            ax.step(r, p, where="post", lw=2, color=color, label=f"{res.class_names[c]} (AP = {ap:.3f})")
            ax.axhline(Y[:, c].mean(), color=color, ls=":", lw=1)
        ax.plot([], [], ls=":", color="gray", label="Prevalencia (línea base)")
        self._finish_unit_axes(ax, "Recall", "Precisión", f"Curva Precision-Recall — {res.display_name}",
                               "lower left")
        self._save(fig, f"{d}/pr")

    @staticmethod
    def _finish_unit_axes(ax, xlabel: str, ylabel: str, title: str, loc: str) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc=loc, fontsize=8, frameon=True)

    def _plot_curve(self, curve: CurveData, title: str, relpath: str) -> None:
        fig, ax = self._fig()
        for mean, std, lbl, col in ((curve.train_mean, curve.train_std, "Entrenamiento", self.colors[0]),
                                    (curve.val_mean, curve.val_std, "Validación cruzada", self.colors[1])):
            ax.plot(curve.x, mean, "o-", lw=2, ms=5, color=col, label=lbl)
            ax.fill_between(curve.x, mean - std, mean + std, alpha=0.2, color=col)
        if curve.best_x is not None:
            ax.axvline(curve.best_x, color="black", ls="--", lw=1, label=f"Óptimo = {curve.best_x:g}")
        if curve.log_x:
            ax.set_xscale("log")
        ax.set_xlabel(curve.x_label)
        ax.set_ylabel(curve.y_label)
        ax.set_title(title)
        if curve.note:
            ax.text(0.01, 0.01, curve.note, transform=ax.transAxes, fontsize=7, color="gray")
        ax.legend(fontsize=8)
        self._save(fig, relpath)

    def plot_feature_importance(self, res: ModelResult, d: str) -> None:
        """Top 15 importancias en barras horizontales ordenadas."""
        imp = res.feature_importances.head(15)[::-1]
        fig, ax = self._fig((7, max(3, 0.35 * len(imp) + 1)))
        ax.barh(imp.index.astype(str), imp.values, color=self.colors[0])
        ax.set_xlabel("Importancia (reducción media de impureza)")
        ax.set_ylabel("Variable")
        ax.set_title(f"Importancia de variables — {res.display_name}")
        self._save(fig, f"{d}/feature_importance")

    def plot_decision_surface(self, res: ModelResult, d: str) -> None:
        """``contourf`` de la clase predicha + puntos de test en el plano PCA 1-2."""
        s = res.decision_surface
        k = len(res.class_names)
        cmap = matplotlib.colors.ListedColormap(self.colors[:k])
        fig, ax = self._fig((7, 5.8))
        ax.contourf(s.xx, s.yy, s.zz, levels=np.arange(k + 1) - 0.5, cmap=cmap, alpha=0.25)
        for c in range(k):
            m = s.y == c
            ax.scatter(s.X_2d[m, 0], s.X_2d[m, 1], s=14, color=self.colors[c], edgecolor="white",
                       linewidth=0.4, label=res.class_names[c])
        ax.set_xlabel(f"PC1 ({100 * s.explained_variance[0]:.1f}% var.)")
        ax.set_ylabel(f"PC2 ({100 * s.explained_variance[1]:.1f}% var.)")
        ax.set_title(f"Superficie de decisión — {res.display_name}")
        ax.text(0.01, 0.01, "Sección 2D del espacio original (PCA 1-2 estandarizado); puntos = test",
                transform=ax.transAxes, fontsize=7, color="gray")
        ax.legend(title="Clase real", fontsize=8, loc="best")
        self._save(fig, f"{d}/decision_surface")

    # -------------------------------------------------------------- regresión
    def plot_pred_vs_true(self, res: ModelResult, d: str) -> None:
        """Real vs. predicho, recta y = x, banda ±1,96·σ de residuos y métricas."""
        y, yhat = res.y_true, res.y_pred
        sigma = float(np.std(y - yhat, ddof=1))
        lo, hi = float(min(y.min(), yhat.min())), float(max(y.max(), yhat.max()))
        line = np.linspace(lo, hi, 100)
        fig, ax = self._fig((6.5, 6))
        ax.fill_between(line, line - 1.96 * sigma, line + 1.96 * sigma, color=self.colors[1],
                        alpha=0.18, label="±1,96·σ residuos (≈95%)")
        ax.scatter(y, yhat, s=14, alpha=0.6, color=self.colors[0], edgecolor="white", linewidth=0.3,
                   label="Observaciones de test")
        ax.plot(line, line, color="black", lw=1.5, ls="--", label="y = x")
        m = res.metrics
        ax.text(0.03, 0.97, f"R² = {m['r2']:.3f}\nRMSE = {m['rmse']:.4g}\nMAE = {m['mae']:.4g}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
        ax.set_xlabel("Valor real")
        ax.set_ylabel("Valor predicho")
        ax.set_title(f"Real vs. predicho — {res.display_name}")
        ax.legend(loc="lower right", fontsize=8)
        self._save(fig, f"{d}/pred_vs_true")

    def plot_residuals(self, res: ModelResult, d: str) -> None:
        """Histograma + KDE de residuos y residuos vs. predicho."""
        r = res.y_true - res.y_pred
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
        sns.histplot(r, kde=True, ax=a1, color=self.colors[0], edgecolor="white")
        a1.axvline(0, color="black", ls="--", lw=1)
        a1.set_xlabel("Residuo (real − predicho)")
        a1.set_ylabel("Frecuencia")
        a1.set_title("Distribución de residuos")
        a2.scatter(res.y_pred, r, s=12, alpha=0.6, color=self.colors[0])
        a2.axhline(0, color="black", ls="--", lw=1)
        a2.set_xlabel("Valor predicho")
        a2.set_ylabel("Residuo")
        a2.set_title("Residuos vs. predicho")
        fig.suptitle(f"Análisis de residuos — {res.display_name}", fontweight="bold")
        fig.tight_layout()
        self._save(fig, f"{d}/residuals")

    # ------------------------------------------------------------ comparativas
    def plot_comparisons(self, results: list[ModelResult]) -> None:
        """ROC/PR macro de todos los modelos y barras de métricas."""
        clf = [r for r in results if r.task == "classification" and r.y_score is not None]
        if clf:
            self.plot_roc_comparison(clf)
            self.plot_pr_comparison(clf)
        if results:
            self.plot_metrics_comparison(results)

    def plot_roc_comparison(self, results: list[ModelResult]) -> None:
        """Curva ROC (macro OvR, o clase positiva en binaria) de cada modelo."""
        fig, ax = self._fig((6.5, 6))
        for i, r in enumerate(results):
            if len(r.class_names) == 2:
                fpr, tpr, _ = roc_curve(r.y_true, r.y_score[:, 1])
                fpr, tpr = np.r_[0.0, fpr], np.r_[0.0, tpr]
                a = auc(fpr, tpr)
            else:
                fpr, tpr, a = self._roc_macro(r)
            ax.plot(fpr, tpr, lw=2, color=self.colors[i % 10], label=f"{r.display_name} (AUC = {a:.3f})")
        ax.plot([0, 1], [0, 1], ls=":", color="gray", lw=1, label="Azar")
        kind = "clase positiva" if len(results[0].class_names) == 2 else "macro OvR"
        self._finish_unit_axes(ax, "Tasa de falsos positivos (FPR)", "Tasa de verdaderos positivos (TPR)",
                               f"Comparación ROC ({kind})", "lower right")
        self._save(fig, "comparison/roc_comparison")

    def plot_pr_comparison(self, results: list[ModelResult]) -> None:
        """Curva Precision-Recall (micro en multiclase) de cada modelo."""
        fig, ax = self._fig((6.5, 6))
        for i, r in enumerate(results):
            Y = self._binarized(r)
            if len(r.class_names) == 2:
                p, rc, _ = precision_recall_curve(Y[:, 1], r.y_score[:, 1])
            else:
                p, rc, _ = precision_recall_curve(Y.ravel(), r.y_score.ravel())
            ax.step(rc, p, where="post", lw=2, color=self.colors[i % 10],
                    label=f"{r.display_name} (AUC-PR = {auc(rc, p):.3f})")
        kind = "clase positiva" if len(results[0].class_names) == 2 else "micro"
        self._finish_unit_axes(ax, "Recall", "Precisión", f"Comparación Precision-Recall ({kind})", "lower left")
        self._save(fig, "comparison/pr_comparison")

    def plot_metrics_comparison(self, results: list[ModelResult]) -> None:
        """Barras agrupadas de métricas de test por modelo + CV media ± desviación."""
        clf = results[0].task == "classification"
        keys = (["accuracy", "balanced_accuracy", "f1_macro"] if clf else ["r2"])
        names = [r.display_name for r in results]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
        width = 0.8 / len(keys)
        x = np.arange(len(results))
        for j, k in enumerate(keys):
            a1.bar(x + j * width - 0.4 + width / 2, [r.metrics.get(k, np.nan) for r in results],
                   width * 0.92, color=self.colors[j], label=k)
        a1.set_xticks(x, names, rotation=30, ha="right")
        a1.set_ylabel("Valor en test")
        a1.set_title("Métricas en el conjunto de prueba")
        a1.legend(fontsize=8)
        cv_mean = [r.metrics["cv_mean"] for r in results]
        cv_std = [r.metrics["cv_std"] for r in results]
        a2.bar(x, cv_mean, yerr=cv_std, capsize=4, color=self.colors[0])
        a2.set_xticks(x, names, rotation=30, ha="right")
        a2.set_ylabel("F1 macro (CV)" if clf else "RMSE (CV)")
        a2.set_title("Validación cruzada: media ± desviación")
        fig.suptitle("Comparación de modelos", fontweight="bold")
        fig.tight_layout()
        self._save(fig, "comparison/metrics")

    # ------------------------------------------------------------------ K-Means
    def plot_clustering(self, res: ClusteringResult, feature_names: list[str] | None = None) -> None:
        """Codo, índices por K, siluetas, proyección PCA y perfiles."""
        self.plot_elbow(res)
        self.plot_k_indices(res)
        self.plot_silhouette(res)
        self.plot_clusters_pca(res)
        self.plot_cluster_profiles(res)

    def plot_elbow(self, res: ClusteringResult) -> None:
        """Inercia vs. K con la cuerda de Kneedle y el codo anotado."""
        ks, inertia = res.k_values, res.inertia
        fig, ax = self._fig()
        ax.plot(ks, inertia, "o-", lw=2, ms=6, color=self.colors[0], label="Inercia (SSE intra-clúster)")
        ax.plot([ks[0], ks[-1]], [inertia[0], inertia[-1]], ls=":", color="gray", lw=1.5,
                label="Cuerda (Kneedle)")
        if res.elbow_found:
            i = int(np.where(ks == res.elbow_k)[0][0])
            ax.annotate(f"Codo: K = {res.elbow_k}", xy=(ks[i], inertia[i]),
                        xytext=(ks[i] + 0.3 * (ks[-1] - ks[0]) / 2, inertia[i] + 0.25 * np.ptp(inertia)),
                        arrowprops=dict(arrowstyle="->", color="black"), fontsize=10)
        else:
            ax.text(0.5, 0.9, "Sin codo claro", transform=ax.transAxes, ha="center")
        ax.axvline(res.best_k, color=self.colors[3], ls="--", lw=1, label=f"K elegido = {res.best_k}")
        ax.set_xticks(ks)
        ax.set_xlabel("Número de clústeres K")
        ax.set_ylabel("Inercia")
        ax.set_title("Método del codo (Kneedle)")
        ax.legend(fontsize=8)
        self._save(fig, "unsupervised/elbow")

    def plot_k_indices(self, res: ClusteringResult) -> None:
        """Silueta, Calinski-Harabasz y Davies-Bouldin vs. K, con el K elegido resaltado."""
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        series = [(res.silhouette, "Silueta promedio (↑)"), (res.calinski_harabasz, "Calinski-Harabasz (↑)"),
                  (res.davies_bouldin, "Davies-Bouldin (↓)")]
        for i, (ax, (vals, title)) in enumerate(zip(axes, series)):
            ax.plot(res.k_values, vals, "o-", lw=2, color=self.colors[i])
            j = int(np.where(res.k_values == res.best_k)[0][0])
            ax.scatter([res.best_k], [vals[j]], s=140, facecolor="none", edgecolor="black", lw=2,
                       label=f"K elegido = {res.best_k}", zorder=5)
            ax.set_xticks(res.k_values)
            ax.set_xlabel("K")
            ax.set_ylabel("Índice")
            ax.set_title(title)
            ax.legend(fontsize=8)
        fig.suptitle("Índices de validación interna por K", fontweight="bold")
        fig.tight_layout()
        self._save(fig, "unsupervised/k_indices")

    def plot_silhouette(self, res: ClusteringResult) -> None:
        """Siluetas individuales ordenadas por clúster con línea roja en la media."""
        s, labels, k = res.silhouette_samples, res.labels, res.best_k
        fig, ax = self._fig((7, 6))
        y_low = 10
        for c in range(k):
            vals = np.sort(s[labels == c])
            y_up = y_low + len(vals)
            ax.fill_betweenx(np.arange(y_low, y_up), 0, vals, color=self.colors[c % 10], alpha=0.85,
                             label=f"Clúster {c} (n={len(vals)})")
            ax.text(-0.05, y_low + 0.5 * len(vals), str(c), ha="right", va="center", fontsize=9)
            y_low = y_up + 10
        mean = float(s.mean())
        ax.axvline(mean, color="red", ls="--", lw=1.5, label=f"Media = {mean:.3f}")
        ax.set_yticks([])
        ax.set_xlim(min(-0.1, s.min() - 0.05), 1)
        ax.set_xlabel("Coeficiente de silueta s(i)")
        ax.set_ylabel("Observaciones (agrupadas por clúster)")
        ax.set_title(f"Diagrama de siluetas — K = {k}")
        ax.legend(fontsize=8, loc="lower right")
        self._save(fig, f"unsupervised/silhouette_k{k}")

    def plot_clusters_pca(self, res: ClusteringResult) -> None:
        """Observaciones por clúster y centroides en el plano PCA 1-2."""
        fig, ax = self._fig((7, 6))
        for c in range(res.best_k):
            m = res.labels == c
            ax.scatter(res.X_pca[m, 0], res.X_pca[m, 1], s=12, alpha=0.6, color=self.colors[c % 10],
                       label=f"Clúster {c}")
        ax.scatter(res.centroids_pca[:, 0], res.centroids_pca[:, 1], marker="X", s=260,
                   c=[self.colors[c % 10] for c in range(res.best_k)], edgecolor="black", linewidth=1.5,
                   label="Centroides", zorder=5)
        ax.set_xlabel(f"PC1 ({100 * res.explained_variance[0]:.1f}% var.)")
        ax.set_ylabel(f"PC2 ({100 * res.explained_variance[1]:.1f}% var.)")
        ax.set_title(f"Clústeres proyectados por PCA — K = {res.best_k}")
        ax.legend(fontsize=8, markerscale=0.8)
        self._save(fig, "unsupervised/pca_clusters")

    def plot_cluster_profiles(self, res: ClusteringResult) -> None:
        """Heatmap de z-scores de las medias por clúster (anotado con la media original)."""
        prof = res.cluster_profiles.drop(columns=["n"], errors="ignore")
        if prof.empty:
            return
        z = (prof - prof.mean()) / prof.std(ddof=0).replace(0, 1)
        fig, ax = self._fig((max(6, 0.7 * prof.shape[1] + 3), max(3, 0.6 * prof.shape[0] + 1.5)))
        annot = prof.shape[1] <= config.ANNOTATE_MAX_VARS
        sns.heatmap(z, cmap="RdBu_r", center=0, annot=prof.round(2) if annot else False, fmt="g",
                    annot_kws={"size": 7}, linewidths=0.5, cbar_kws={"label": "z-score entre clústeres"}, ax=ax)
        sizes = res.cluster_profiles.get("n")
        if sizes is not None:
            ax.set_yticklabels([f"{i} (n={int(n)})" for i, n in sizes.items()], rotation=0)
        ax.set_xlabel("Variable (anotación = media original)")
        ax.set_ylabel("Clúster")
        ax.set_title("Perfil de cada clúster")
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        self._save(fig, "unsupervised/cluster_profiles")
