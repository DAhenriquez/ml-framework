"""Escritura de ``metrics.json`` y ``summary.md`` de una corrida."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from core.schemas import ClusteringResult, DatasetBundle, EDAReport, ModelResult

logger = logging.getLogger(__name__)


def _to_jsonable(obj: Any) -> Any:
    """Convierte arrays, Series, DataFrames y escalares NumPy a tipos JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, pd.Series):
        return _to_jsonable(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return _to_jsonable(obj.to_dict(orient="index"))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


class ReportWriter:
    """Genera los reportes textuales de una corrida."""

    def write(self, run_dir: Path, bundle: DatasetBundle, eda: EDAReport | None,
              results: list[ModelResult] | ClusteringResult, figures: list[Path] | None = None,
              failures: dict[str, str] | None = None, notes: list[str] | None = None) -> tuple[Path, Path]:
        """Escribe ``metrics.json`` y ``summary.md``.

        Parameters
        ----------
        run_dir : Path
            Carpeta de la corrida.
        bundle : DatasetBundle
        eda : EDAReport or None
        results : list of ModelResult or ClusteringResult
        figures : list of Path, optional
        failures : dict, optional
            Modelo -> error, de los modelos que fallaron.
        notes : list of str, optional
            Avisos del motor (submuestreo, folds reducidos).

        Returns
        -------
        (Path, Path)
            Rutas de ``metrics.json`` y ``summary.md``.
        """
        run_dir = Path(run_dir)
        payload = {"dataset": bundle.source.name, "task": bundle.task, "target": bundle.target,
                   "target_reason": bundle.target_reason, "dropped_columns": bundle.dropped_columns,
                   "warnings": bundle.warnings, "notes": notes or [], "failures": failures or {}}
        if isinstance(results, ClusteringResult):
            payload["clustering"] = {"selection_rule": results.selection_rule, **results.metrics}
        else:
            payload["models"] = {r.name: {"display_name": r.display_name, "best_params": r.best_params,
                                          "cv_metric": r.cv_metric, "cv_scores": r.cv_scores,
                                          "fit_seconds": r.fit_seconds, "metrics": r.metrics}
                                 for r in results}
        json_path = run_dir / "metrics.json"
        json_path.write_text(json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        md_path = run_dir / "summary.md"
        md_path.write_text(self._markdown(run_dir, bundle, eda, results, figures or [], failures or {},
                                          notes or []), encoding="utf-8")
        logger.info("Reportes escritos en %s", run_dir)
        return json_path, md_path

    # ---------------------------------------------------------------- markdown
    def _markdown(self, run_dir, bundle, eda, results, figures, failures, notes) -> str:
        lines = [f"# Resumen de la corrida — {bundle.source.name}", "",
                 f"- **Filas × columnas (limpias):** {bundle.df.shape[0]} × {bundle.df.shape[1]}",
                 f"- **Tarea:** {bundle.task}", f"- **Target:** {bundle.target or '—'}",
                 f"- **Decisión:** {bundle.target_reason}", ""]
        if bundle.dropped_columns:
            lines += ["## Columnas descartadas", ""]
            lines += [f"- `{c}`: {r}" for c, r in bundle.dropped_columns.items()] + [""]
        if bundle.warnings or notes:
            lines += ["## Avisos", ""] + [f"- {w}" for w in [*bundle.warnings, *notes]] + [""]
        if eda is not None:
            lines += self._eda_section(eda)
        if isinstance(results, ClusteringResult):
            lines += self._clustering_section(results)
        else:
            lines += self._supervised_section(results, failures)
        if figures:
            rel = sorted({f.relative_to(run_dir).as_posix() for f in figures if f.suffix == ".png"})
            lines += ["## Figuras", ""] + [f"- `{f}`" for f in rel] + [""]
        return "\n".join(lines)

    @staticmethod
    def _eda_section(eda: EDAReport) -> list[str]:
        lines = ["## Hallazgos del EDA", ""]
        miss = eda.missing[eda.missing["n_missing"] > 0]
        lines.append("**Valores faltantes:** " + (", ".join(
            f"{c} ({r.n_missing}, {r.pct_missing:.1f}%)" for c, r in miss.iterrows()) or "ninguno"))
        lines.append("")
        lines.append(f"**Pares multicolineales (|r| > {config.HIGH_CORR_THRESHOLD}):** " + (", ".join(
            f"{a}–{b} (r={r:.2f}, {m})" for a, b, r, m in eda.high_corr_pairs[:10]) or "ninguno"))
        lines.append("")
        high_vif = eda.vif[eda.vif > config.VIF_THRESHOLD]
        lines.append(f"**VIF > {config.VIF_THRESHOLD:g}:** " + (", ".join(
            f"{c} ({v:.1f})" for c, v in high_vif.head(10).items()) or "ninguno"))
        lines.append("")
        skewed = eda.skewness[eda.skewness.abs() > config.SKEW_THRESHOLD]
        lines.append("**Asimetría marcada:** " + (", ".join(
            f"{c} ({v:.2f})" for c, v in skewed.items()) or "ninguna"))
        lines.append("")
        out = eda.outliers_iqr[eda.outliers_iqr["n_outliers"] > 0].sort_values("pct", ascending=False)
        lines.append("**Outliers IQR:** " + (", ".join(
            f"{c} ({int(r.n_outliers)}, {r.pct:.1f}%)" for c, r in out.head(10).iterrows()) or "ninguno"))
        lines.append("")
        if eda.low_variance:
            lines.append("**Varianza nula/casi nula:** " + ", ".join(
                f"{c} ({k})" for c, k in eda.low_variance.items()))
            lines.append("")
        return lines

    @staticmethod
    def _supervised_section(results: list[ModelResult], failures: dict[str, str]) -> list[str]:
        if not results:
            return ["## Modelos", "", "Ningún modelo terminó correctamente.", ""]
        clf = results[0].task == "classification"
        head = ("| # | Modelo | F1 macro test | Accuracy test | AUC | CV F1 macro (media ± sd) | Tiempo (s) |"
                if clf else "| # | Modelo | R² test | RMSE test | MAE test | CV RMSE (media ± sd) | Tiempo (s) |")
        lines = ["## Ranking de modelos (por CV)", "", head, "|" + "---|" * 7]
        for i, r in enumerate(results, 1):
            m = r.metrics
            if clf:
                auc = m.get("roc_auc", m.get("roc_auc_macro", float("nan")))
                cells = [f"{m['f1_macro']:.3f}", f"{m['accuracy']:.3f}", f"{auc:.3f}"]
            else:
                cells = [f"{m['r2']:.3f}", f"{m['rmse']:.4g}", f"{m['mae']:.4g}"]
            lines.append(f"| {i} | {r.display_name} | " + " | ".join(cells)
                         + f" | {m['cv_mean']:.3f} ± {m['cv_std']:.3f} | {r.fit_seconds:.1f} |")
        lines += ["", "## Mejores hiperparámetros", ""]
        lines += [f"- **{r.display_name}:** `{r.best_params}`" for r in results]
        if failures:
            lines += ["", "## Modelos que fallaron", ""] + [f"- `{n}`: {e}" for n, e in failures.items()]
        return lines + [""]

    @staticmethod
    def _clustering_section(res: ClusteringResult) -> list[str]:
        m = res.metrics
        rule_lines = res.selection_rule.splitlines() or [""]
        lines = ["## K-Means", "", f"- **K elegido:** {res.best_k}",
                 f"- **Codo (Kneedle):** {res.elbow_k if res.elbow_found else 'sin codo claro'}",
                 f"- **Regla:** {rule_lines[0]}",
                 *[f"  - {'⚠ ' if w.startswith('Aviso:') else ''}{w}" for w in rule_lines[1:]],
                 f"- **Silueta / CH / DB (K final):** {m['silhouette']:.3f} / "
                 f"{m['calinski_harabasz']:.1f} / {m['davies_bouldin']:.3f}",
                 f"- **Inercia media random vs k-means++ (1 init, 10 semillas):** "
                 f"{res.inertia_init_comparison['random']:.2f} vs {res.inertia_init_comparison['k-means++']:.2f}",
                 f"- **Tamaños:** {m['cluster_sizes']}"]
        if res.reference_ari is not None:
            lines.append(f"- **ARI contra la etiqueta de referencia:** {res.reference_ari:.3f}")
        lines += ["", "| K | Inercia | Silueta | Calinski-Harabasz | Davies-Bouldin |", "|---|---|---|---|---|"]
        for k, a, b, c, d in zip(res.k_values, res.inertia, res.silhouette, res.calinski_harabasz,
                                 res.davies_bouldin):
            lines.append(f"| {k} | {a:.2f} | {b:.3f} | {c:.1f} | {d:.3f} |")
        lines += ["", "## Perfiles de clúster (media de variables originales)", "",
                  res.cluster_profiles.round(2).to_markdown() if _has_tabulate() else
                  "```\n" + res.cluster_profiles.round(2).to_string() + "\n```", ""]
        return lines


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401  # pylint: disable=unused-import,import-outside-toplevel
    except ImportError:
        return False
    return True
