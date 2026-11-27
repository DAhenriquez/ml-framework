"""Interfaz de línea de comandos de ml_framework.

Ejemplos
--------
python main.py --data data/raw/heart.csv
python main.py --data data/raw/Mall_Customers.csv
python main.py --data data/insurance.tsv --target charges --models ridge,lasso,mars,gam
python main.py --list-models
python main.py            # modo interactivo

Códigos de salida: 0 = éxito; 1 = error de datos (MLFrameworkError); 2 = error de uso.
"""
from __future__ import annotations

import argparse
import logging
import shlex
import sys
import warnings
from pathlib import Path

import config
from core.exceptions import MLFrameworkError
from core.pipeline import Pipeline
from core.schemas import ClusteringResult, DatasetBundle, RunConfig
from models.registry import describe_models


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos."""
    p = argparse.ArgumentParser(
        prog="main.py", description="ml_framework: EDA, modelado supervisado y K-Means automáticos.")
    p.add_argument("--data", help="Archivo CSV/TSV/Parquet (relativo al directorio actual o a data/).")
    p.add_argument("--target", default=None, help="Columna objetivo (por defecto: detección automática).")
    p.add_argument("--mode", choices=["auto", "supervised", "unsupervised"], default="auto")
    p.add_argument("--models", default=None, help="Lista separada por comas (por defecto: todos los compatibles).")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv", type=int, default=5, help="Número de folds de la validación cruzada.")
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=10)
    p.add_argument("--k-strategy", choices=["vote", "silhouette", "elbow"], default="vote")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--output", default=None, help="Carpeta base de salida (por defecto: reports/).")
    p.add_argument("--no-eda", action="store_true", help="Omitir el EDA.")
    p.add_argument("--list-models", action="store_true", help="Listar los modelos registrados y salir.")
    p.add_argument("-v", "--verbose", action="store_true", help="Log en nivel DEBUG y traceback completo.")
    return p


def resolve_data_path(raw: str) -> Path:
    """Busca el archivo relativo al directorio actual, a ``data/`` y a ``data/raw/``."""
    candidates = [Path(raw), config.PROJECT_ROOT / raw, config.DATA_DIR / raw, config.RAW_DIR / raw]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return Path(raw)


def args_to_config(args: argparse.Namespace) -> RunConfig:
    """Convierte los argumentos en un ``RunConfig``."""
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    return RunConfig(data_path=resolve_data_path(args.data), target=args.target, mode=args.mode,
                     models=models, test_size=args.test_size, cv_folds=args.cv, k_min=args.k_min,
                     k_max=args.k_max, k_strategy=args.k_strategy, seed=args.seed,
                     output_dir=Path(args.output) if args.output else None, skip_eda=args.no_eda)


def setup_logging(verbose: bool) -> None:
    """Consola en INFO (o DEBUG con -v); el archivo run.log lo agrega el Pipeline."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
    root.addHandler(console)
    for noisy in ("matplotlib", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.simplefilter("ignore", category=UserWarning)   # se informan vía logging


def print_models() -> None:
    """Imprime la tabla de modelos registrados."""
    print(f"{'nombre':<15}{'modelo':<16}{'tareas':<30}{'escala':<8}{'lento':<6}")
    for row in describe_models():
        print(f"{row['name']:<15}{row['display_name']:<16}{row['tasks']:<30}{row['scaling']:<8}{row['slow']:<6}")


def interactive() -> argparse.Namespace:
    """Modo interactivo: elige archivo, target, modo y modelos."""
    files = sorted(p for p in config.DATA_DIR.rglob("*")
                   if p.suffix.lower() in config.SUPPORTED_EXTENSIONS and p.is_file())
    if not files:
        raise MLFrameworkError(f"No hay archivos de datos en {config.DATA_DIR}.")
    print("Archivos disponibles en data/:")
    for i, f in enumerate(files, 1):
        print(f"  [{i}] {f.relative_to(config.PROJECT_ROOT).as_posix()}")
    idx = _ask_int("Número de archivo", 1, len(files))
    target = input("Columna objetivo (Enter = automático): ").strip() or None
    mode = input("Modo [auto/supervised/unsupervised] (Enter = auto): ").strip() or "auto"
    if mode not in ("auto", "supervised", "unsupervised"):
        print("Modo inválido; se usa 'auto'.")
        mode = "auto"
    data = files[idx - 1].relative_to(config.PROJECT_ROOT).as_posix()
    target, mode = confirm_target(data, target, mode)
    models = None
    if mode != "unsupervised":
        models = input("Modelos separados por coma (Enter = todos): ").strip() or None
    args = build_parser().parse_args([])
    args.data, args.target, args.mode, args.models = data, target, mode, models
    cmd = ["python", "main.py", "--data", args.data]
    cmd += ["--target", target] if target else []
    cmd += ["--mode", mode] if mode != "auto" else []
    cmd += ["--models", models] if models else []
    print("Comando equivalente:", " ".join(shlex.quote(c) for c in cmd))
    return args


def confirm_target(data: str, target: str | None, mode: str) -> tuple[str | None, str]:
    """Muestra la decisión de target y pide confirmación (s/n).

    Returns
    -------
    (target, mode)
        Posiblemente corregidos por el usuario.
    """
    while True:
        cfg = RunConfig(data_path=resolve_data_path(data), target=target, mode=mode)
        try:
            bundle = Pipeline().preview(cfg)
        except MLFrameworkError as exc:
            if target is None:
                raise
            print(f"ERROR: {exc}")
            target = input("Columna objetivo (Enter = automático): ").strip() or None
            continue
        print_target_banner(bundle)
        if bundle.task == "clustering":
            if mode == "unsupervised" or _yes("¿Continuar con K-Means? (s/n): "):
                return target, mode
        elif _yes(f"¿Es '{bundle.target}' la etiqueta correcta? (s/n): "):
            return bundle.target, mode
        cols = list(bundle.df.columns)
        print("Columnas:", ", ".join(cols))
        choice = input("Escriba otra columna objetivo, o Enter para modo no supervisado: ").strip()
        if not choice:
            return None, "unsupervised"
        target, mode = choice, "auto"


def _yes(prompt: str) -> bool:
    return input(prompt).strip().lower() in ("s", "si", "sí", "y", "yes", "")


def print_target_banner(bundle: DatasetBundle) -> None:
    """Imprime de forma destacada la decisión de target y la tarea."""
    bar = "=" * 78
    header = f"DECISIÓN DE TARGET  ->  tarea: {bundle.task.upper()}  |  target: {bundle.target or '—'}"
    print("\n".join(["", bar, header, bundle.target_reason, bar, ""]), flush=True)


def _ask_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        raw = input(f"{prompt} [{lo}-{hi}]: ").strip()
        if raw.isdigit() and lo <= int(raw) <= hi:
            return int(raw)
        print("Valor inválido.")


def print_summary(pipe: Pipeline, run_dir: Path) -> None:
    """Tabla resumen final en consola."""
    res = pipe.results
    print()
    if isinstance(res, ClusteringResult):
        m = res.metrics
        print(f"K-Means: K elegido = {res.best_k}  |  silueta = {m['silhouette']:.3f}  |  "
              f"CH = {m['calinski_harabasz']:.1f}  |  DB = {m['davies_bouldin']:.3f}")
        rule, *details = res.selection_rule.splitlines() or [""]
        print(f"Regla: {rule}")
        for line in details:
            print(f"  {line}")
        if res.reference_ari is not None:
            print(f"ARI contra '{pipe.bundle.reference_target}': {res.reference_ari:.3f} "
                  "(1 = coincidencia perfecta, 0 = azar)")
    elif res:
        clf = res[0].task == "classification"
        key, lbl = ("f1_macro", "F1 macro test") if clf else ("rmse", "RMSE test")
        cv_lbl = "CV F1 macro" if clf else "CV RMSE"
        print(f"{'Modelo':<16}{lbl:>14}{cv_lbl + ' (media ± sd)':>28}{'Tiempo (s)':>12}")
        for r in res:
            m = r.metrics
            print(f"{r.display_name:<16}{m[key]:>14.4f}{m['cv_mean']:>18.4f} ± {m['cv_std']:<7.4f}"
                  f"{r.fit_seconds:>12.1f}")
    else:
        print("Ningún modelo terminó correctamente; revise run.log.")
    print(f"\nReportes en: {run_dir}")


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada de la CLI."""
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    if args.list_models:
        print_models()
        return 0
    try:
        if not argv:
            args = interactive()
        elif not args.data:
            parser.error("Debe indicar --data <archivo> (o ejecutar sin argumentos para el modo interactivo).")
        pipe = Pipeline(on_bundle=print_target_banner)
        run_dir = pipe.run(args_to_config(args))
    except MLFrameworkError as exc:
        if args.verbose:
            raise
        print(f"\nERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nInterrumpido por el usuario.", file=sys.stderr)
        return 1
    print_summary(pipe, run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
