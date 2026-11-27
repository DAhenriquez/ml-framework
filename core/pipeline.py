"""Fachada del sistema (patrón Facade): coordina, no calcula.

``Pipeline.run`` crea la carpeta de la corrida, carga los datos, ejecuta el
EDA, enruta hacia el motor supervisado o K-Means y delega métricas, gráficos
y reportes al paquete ``evaluation``.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

import config
from core.eda import EDAAnalyzer
from core.exceptions import MLFrameworkError
from core.loader import DataLoader
from core.schemas import ClusteringResult, DatasetBundle, ModelResult, RunConfig
from evaluation.metrics import MetricsCalculator
from evaluation.report_writer import ReportWriter
from evaluation.visualizer import Visualizer
from models.supervised.engine import SupervisedEngine
from models.unsupervised.kmeans_engine import KMeansEngine

logger = logging.getLogger(__name__)


class Pipeline:
    """Orquestador de una corrida completa.

    Parameters
    ----------
    on_bundle : callable, optional
        Se invoca con el ``DatasetBundle`` apenas se cargan los datos (la CLI lo usa
        para mostrar de forma destacada la decisión de target).

    Attributes
    ----------
    bundle_ : DatasetBundle
    results_ : list of ModelResult or ClusteringResult
    run_dir_ : Path
    """

    def __init__(self, on_bundle: Callable[[DatasetBundle], None] | None = None) -> None:
        self.on_bundle = on_bundle
        self.loader = DataLoader()
        self.eda = EDAAnalyzer()
        self.metrics = MetricsCalculator()
        self.writer = ReportWriter()

    def run(self, cfg: RunConfig) -> Path:
        """Ejecuta la corrida y devuelve la carpeta de reportes.

        Raises
        ------
        MLFrameworkError
            Se registra en ``run.log`` y se relanza hacia la CLI.
        """
        self.run_dir_ = self._make_run_dir(cfg)
        handler = self._attach_log(self.run_dir_)
        try:
            self._execute(cfg)
        except MLFrameworkError as exc:
            logger.error("%s: %s", type(exc).__name__, exc)
            raise
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
        return self.run_dir_

    @staticmethod
    def _make_run_dir(cfg: RunConfig) -> Path:
        base = Path(cfg.output_dir) if cfg.output_dir else config.REPORTS_DIR
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = base / f"{Path(cfg.data_path).stem}_{stamp}"
        suffix = 1
        while run_dir.exists():
            run_dir = base / f"{Path(cfg.data_path).stem}_{stamp}_{suffix}"
            suffix += 1
        run_dir.mkdir(parents=True)
        return run_dir

    @staticmethod
    def _attach_log(run_dir: Path) -> logging.Handler:
        handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        return handler

    def _execute(self, cfg: RunConfig) -> None:
        logger.info("Corrida: %s", cfg)
        self.bundle_ = self.loader.load(Path(cfg.data_path), cfg.target, cfg.mode)
        if self.on_bundle is not None:
            self.on_bundle(self.bundle_)
        viz = Visualizer(self.run_dir_)
        report = None
        if not cfg.skip_eda:
            report = self.eda.analyze(self.bundle_)
            viz.plot_eda(report)
        if self.bundle_.task == "clustering":
            self.results_ = self._run_clustering(cfg, viz)
            failures, notes = {}, []
        else:
            self.results_, failures, notes = self._run_supervised(cfg, viz)
        self.writer.write(self.run_dir_, self.bundle_, report, self.results_, viz.saved, failures, notes)

    def _run_clustering(self, cfg: RunConfig, viz: Visualizer) -> ClusteringResult:
        res = KMeansEngine(cfg).run(self.bundle_)
        self.metrics.clustering(res)
        viz.plot_clustering(res)
        return res

    def _run_supervised(self, cfg: RunConfig, viz: Visualizer):
        engine = SupervisedEngine(cfg)
        results, self.pipelines_ = engine.run(self.bundle_)
        for res in results:
            self.metrics.compute(res)
            viz.plot_model(res)
        viz.plot_comparisons(results)
        return results, engine.failures_, engine.notes_

    def preview(self, cfg: RunConfig) -> DatasetBundle:
        """Carga los datos y detecta el target sin entrenar (para confirmar en modo interactivo)."""
        return self.loader.load(Path(cfg.data_path), cfg.target, cfg.mode)

    @property
    def bundle(self) -> DatasetBundle:
        """Datos de la última corrida."""
        return self.bundle_

    @property
    def results(self) -> list[ModelResult] | ClusteringResult:
        """Resultados de la última corrida."""
        return self.results_
