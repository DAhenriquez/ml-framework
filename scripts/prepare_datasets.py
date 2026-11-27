"""Genera variantes de formato a partir de ``data/raw/`` para ejercitar el lector.

Sin alterar los valores, produce:

- ``data/insurance.tsv``             (lectura TSV)
- ``data/cc_general.parquet``        (lectura Parquet)
- ``data/heart_latin1.csv``          (latin-1, separador ';', coma decimal, nombres con tildes)

El enrutamiento automático a K-Means se prueba con ``data/cc_general.parquet`` y
``data/raw/Mall_Customers.csv``; el ARI contra la etiqueta real, con
``python main.py --data data/raw/heart.csv --mode unsupervised``.

Uso
---
python scripts/prepare_datasets.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)

HEART_ES = {"Age": "Edad", "Sex": "Sexo", "ChestPainType": "TipoDolorPecho",
            "RestingBP": "PresiónReposo", "Cholesterol": "Colesterol", "FastingBS": "GlucemiaAyunas",
            "RestingECG": "ECGReposo", "MaxHR": "FrecuenciaMáx", "ExerciseAngina": "AnginaEjercicio",
            "Oldpeak": "DepresiónST", "ST_Slope": "PendienteST", "HeartDisease": "EnfermedadCardíaca"}


def _require(name: str) -> Path:
    path = config.RAW_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Falta {path.relative_to(config.PROJECT_ROOT)}; vea README (Datasets).")
    return path


def prepare(out_dir: Path = config.DATA_DIR) -> list[Path]:
    """Crea las tres variantes y devuelve sus rutas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    ins = pd.read_csv(_require("insurance.csv"))
    ins.to_csv(out_dir / "insurance.tsv", sep="\t", index=False)
    written.append(out_dir / "insurance.tsv")
    cc = pd.read_csv(_require("CC_GENERAL.csv"))
    cc.to_parquet(out_dir / "cc_general.parquet", index=False)
    written.append(out_dir / "cc_general.parquet")
    heart = pd.read_csv(_require("heart.csv"))
    heart.rename(columns=HEART_ES).to_csv(out_dir / "heart_latin1.csv", sep=";", decimal=",",
                                          index=False, encoding="latin-1")
    written.append(out_dir / "heart_latin1.csv")
    return written


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for p in prepare():
        logger.info("Generado %s", p.relative_to(config.PROJECT_ROOT).as_posix())
