"""Ingesta universal, limpieza estructural y detección automática del target.

``DataLoader`` lee CSV/TSV/Parquet tolerando separadores (``, ; | \\t``),
codificaciones (utf-8, utf-8-sig, latin-1) y decimales con coma; limpia el
DataFrame y descarta columnas identificador, fecha o texto libre.
``TargetDetector`` decide si existe una variable objetivo y el tipo de tarea;
si no la hay, emite :class:`NoTargetWarning` y enruta hacia K-Means.
"""
from __future__ import annotations

import csv
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

import config
from core.exceptions import (EmptyDatasetError, InsufficientDataError, NoTargetWarning,
                             TargetError, TargetNotFoundError, UnsupportedFormatError,
                             DataLoadError)
from core.dtypes import is_categorical_series, is_numeric_series, split_feature_types
from core.schemas import DatasetBundle, Task

logger = logging.getLogger(__name__)

ID_PATTERN = re.compile(r"^(id|.*_id|id_.*|index|unnamed.*)$", re.IGNORECASE)
DATE_PATTERN = re.compile(r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}")
SNIFF_DELIMITERS = ",;|\t"
AUTO_TARGET_HINT = ("Si no es la etiqueta, vuelva a ejecutar con --mode unsupervised "
                    "o indique la columna correcta con --target <columna>.")


def _norm(name: str) -> str:
    """Normaliza un nombre de columna para comparaciones (minúsculas, sin espacios)."""
    return re.sub(r"\s+", "", str(name)).lower()


def _is_text(s: pd.Series) -> bool:
    """Columna de texto/categórica (object, string, category o bool)."""
    return is_categorical_series(s)


def _is_integer_like(s: pd.Series) -> bool:
    """Numérica no booleana cuyos valores no nulos son todos enteros."""
    if not is_numeric_series(s):
        return False
    v = s.dropna().to_numpy(dtype=float)
    return v.size > 0 and bool(np.all(np.mod(v, 1) == 0))


class TargetDetector:
    """Reglas ordenadas para decidir la variable objetivo y la tarea (Parte III.2)."""

    def detect(self, df: pd.DataFrame, user_target: str | None) -> tuple[str | None, Task, str]:
        """Devuelve ``(target, task, explicación textual de la decisión)``.

        Parameters
        ----------
        df : DataFrame
            Datos ya limpios.
        user_target : str or None
            Columna indicada por el usuario (``--target``).

        Raises
        ------
        TargetNotFoundError
            Si ``user_target`` no coincide con ninguna columna.
        """
        if user_target is not None:
            col = self._match_user_target(df, user_target)
            return col, self.task_for(df[col]), f"Se tomó '{col}' como target porque se indicó con --target."
        hinted = [c for c in df.columns if _norm(c) in config.TARGET_NAME_HINTS]
        if hinted:
            col = hinted[-1]
            return col, self.task_for(df[col]), (
                f"Se tomó '{col}' como target porque su nombre es típico de una variable objetivo. "
                + AUTO_TARGET_HINT)
        last = df.columns[-1]
        if self._is_class_like(df[last]):
            return last, "classification", self._position_message(df[last])
        return None, "clustering", self._no_target_message(df[last])

    @staticmethod
    def _position_message(s: pd.Series) -> str:
        nun = s.nunique(dropna=True)
        if _is_integer_like(s):
            values = ", ".join(str(v) for v in np.sort(s.dropna().unique().astype(int)))
            kind = f"columna entera con códigos de clase consecutivos ({nun} valores: {values})"
        else:
            kind = f"columna categórica ({nun} valores)"
        return f"Se tomó '{s.name}' como target porque es la última {kind}. " + AUTO_TARGET_HINT

    @staticmethod
    def _match_user_target(df: pd.DataFrame, user_target: str) -> str:
        matches = [c for c in df.columns if _norm(c) == _norm(user_target)]
        if not matches:
            raise TargetNotFoundError(
                f"La columna objetivo '{user_target}' no existe. Columnas disponibles: "
                f"{list(df.columns)}. Revise el nombre o omita --target para detección automática.")
        return matches[0]

    @staticmethod
    def _is_class_like(s: pd.Series) -> bool:
        nun = s.nunique(dropna=True)
        if _is_text(s):
            return 2 <= nun <= config.MAX_CLASSES
        if not _is_integer_like(s):
            return False
        values = np.sort(s.dropna().unique().astype(int))
        consecutive = values[0] in (0, 1) and np.array_equal(values, np.arange(values[0], values[0] + nun))
        return (2 <= nun <= config.MAX_CODE_CLASSES
                and nun / max(len(s), 1) <= config.MAX_CLASS_RATIO and consecutive)

    @staticmethod
    def task_for(s: pd.Series) -> Task:
        """Clasificación si es texto/bool o entero con pocas clases; si no, regresión."""
        if _is_text(s):
            return "classification"
        if _is_integer_like(s) and s.nunique() <= config.MAX_CLASSES:
            return "classification"
        return "regression"

    @staticmethod
    def _no_target_message(last: pd.Series) -> str:
        kind = "categórica con demasiadas clases" if _is_text(last) else "numérica continua"
        if _is_integer_like(last):
            kind = "entera pero no parece un código de clase (valores no consecutivos desde 0/1)"
        return (
            "No se especificó --target y no se encontró una columna objetivo evidente "
            f"(ningún nombre del tipo target/label/clase y la última columna '{last.name}' es {kind}). "
            "Se asume un problema NO SUPERVISADO y se ejecutará el motor K-Means. "
            "Si el dataset sí tiene etiqueta, vuelva a ejecutar con --target <columna>.")


class DataLoader:
    """Lector tolerante de datos tabulares.

    Parameters
    ----------
    encodings : tuple of str
        Codificaciones a probar en orden.
    """

    def __init__(self, encodings: tuple[str, ...] = config.ENCODINGS) -> None:
        self.encodings = encodings
        self.detector = TargetDetector()

    # ------------------------------------------------------------------ lectura
    def read_raw(self, path: Path) -> pd.DataFrame:
        """Lee el archivo según su extensión, sin limpieza.

        Raises
        ------
        UnsupportedFormatError
            Extensión no soportada.
        DataLoadError
            Ninguna codificación permitió leer el archivo.
        """
        path = Path(path)
        ext = path.suffix.lower()
        if ext not in config.SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(
                f"Formato '{ext}' no soportado para {path.name}. "
                f"Use uno de: {', '.join(config.SUPPORTED_EXTENSIONS)}.")
        if not path.exists():
            raise DataLoadError(f"No se encontró el archivo {path}. Revise la ruta indicada en --data.")
        if ext == ".parquet":
            return pd.read_parquet(path)
        for enc in self.encodings:
            try:
                text = path.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
            logger.info("Archivo %s leído con codificación %s", path.name, enc)
            sep = "\t" if ext in (".tsv", ".tab") else self._sniff(text)
            return self._read_delimited(path, enc, sep, text)
        raise DataLoadError(f"No se pudo decodificar {path.name} con {self.encodings}.")

    @staticmethod
    def _sniff(text: str) -> str:
        sample = "\n".join(text.splitlines()[:50])
        try:
            return csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS).delimiter
        except csv.Error:
            return ","

    @staticmethod
    def _read_delimited(path: Path, enc: str, sep: str, text: str) -> pd.DataFrame:
        if not text.strip():
            raise EmptyDatasetError(f"El archivo {path.name} está vacío.")
        df = pd.read_csv(path, sep=sep, encoding=enc, engine="python")
        if df.shape[1] == 1:
            head = text[:5000]
            for alt in (";", "|", "\t", ","):
                if alt != sep and alt in head:
                    logger.info("Una sola columna con sep=%r; reintentando con %r", sep, alt)
                    df = pd.read_csv(path, sep=alt, encoding=enc, engine="python")
                    if df.shape[1] > 1:
                        break
        return df

    # ----------------------------------------------------------------- limpieza
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = self._dedupe([str(c).replace("﻿", "").strip() for c in df.columns])
        n_rows, n_cols = df.shape
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if df.shape != (n_rows, n_cols):
            logger.info("Eliminadas %d filas y %d columnas 100%% vacías",
                        n_rows - df.shape[0], n_cols - df.shape[1])
        n_dup = int(df.duplicated().sum())
        if n_dup:
            df = df.drop_duplicates().reset_index(drop=True)
            logger.info("Eliminadas %d filas duplicadas", n_dup)
        for col in df.columns:
            df[col] = self._coerce_column(df[col])
        return df.reset_index(drop=True)

    @staticmethod
    def _dedupe(names: list[str]) -> list[str]:
        seen: dict[str, int] = {}
        out = []
        for n in names:
            if n in seen:
                seen[n] += 1
                out.append(f"{n}_{seen[n]}")
            else:
                seen[n] = 0
                out.append(n)
        return out

    @staticmethod
    def _coerce_column(s: pd.Series) -> pd.Series:
        """Convierte texto numérico (incluida coma decimal) y booleanos a número."""
        if ptypes.is_bool_dtype(s):
            return s.astype(int)
        if not (ptypes.is_string_dtype(s) or ptypes.is_object_dtype(s)):
            return s
        s = s.astype("string").str.strip().astype(object).where(s.notna(), np.nan)
        non_null = s.dropna()
        if non_null.empty:
            return s
        for candidate in (non_null, non_null.str.replace(",", ".", regex=False)):
            conv = pd.to_numeric(candidate, errors="coerce")
            if conv.notna().mean() >= config.DECIMAL_COMMA_RATIO:
                out = pd.Series(np.nan, index=s.index, dtype=float)
                out.loc[conv.index] = conv
                return out
        return s

    # -------------------------------------------------------------- descartes
    def _drop_columns(self, df: pd.DataFrame, keep: str | None) -> tuple[pd.DataFrame, dict[str, str]]:
        dropped: dict[str, str] = {}
        n = len(df)
        for col in df.columns:
            if keep is not None and _norm(col) == _norm(keep):
                continue
            reason = self._drop_reason(df[col], n)
            if reason:
                dropped[col] = reason
        if dropped:
            logger.info("Columnas descartadas: %s", dropped)
        return df.drop(columns=list(dropped)), dropped

    @staticmethod
    def _drop_reason(s: pd.Series, n: int) -> str | None:
        nun = s.nunique(dropna=True)
        if ID_PATTERN.match(str(s.name)):
            return "identificador (nombre)"
        if (_is_integer_like(s) or _is_text(s)) and nun == n:
            return "identificador (valores únicos por fila)"
        if ptypes.is_datetime64_any_dtype(s):
            return "fecha/hora"
        if _is_text(s):
            sample = s.dropna().astype(str).head(200)
            if len(sample) and sample.str.match(DATE_PATTERN).all():
                return "fecha/hora"
            if nun > config.FREE_TEXT_RATIO * n:
                return "texto libre (alta cardinalidad)"
        return None

    # ------------------------------------------------------------- punto de entrada
    def load(self, path: Path, target: str | None = None, mode: str = "auto") -> DatasetBundle:
        """Lee, limpia, detecta el target y empaqueta el resultado.

        Parameters
        ----------
        path : Path
            Archivo CSV/TSV/Parquet.
        target : str, optional
            Columna objetivo indicada por el usuario.
        mode : {"auto", "supervised", "unsupervised"}

        Returns
        -------
        DatasetBundle

        Raises
        ------
        EmptyDatasetError, InsufficientDataError, TargetNotFoundError, TargetError
        """
        path = Path(path)
        raw = self.read_raw(path)
        if raw.empty or raw.shape[1] == 0:
            raise EmptyDatasetError(f"El archivo {path.name} no contiene datos.")
        df, dropped = self._drop_columns(self._clean(raw), target)
        if len(df) < config.MIN_ROWS:
            raise InsufficientDataError(
                f"El dataset tiene {len(df)} filas útiles; se requieren al menos {config.MIN_ROWS}.")
        if df.shape[1] == 0:
            raise EmptyDatasetError("Tras descartar columnas no quedan variables utilizables.")
        tgt, task, reason = self.detector.detect(df, target)
        bundle_warnings: list[str] = []
        logger.debug(reason)
        return self._finalize(df, path, tgt, task, reason, mode, dropped, bundle_warnings)

    def _finalize(self, df, path, tgt, task, reason, mode, dropped, bundle_warnings) -> DatasetBundle:
        reference = None
        if mode == "supervised" and tgt is None:
            raise TargetError(
                "Se forzó --mode supervised pero no se detectó una columna objetivo. "
                "Indique la columna con --target <columna>.")
        if mode == "unsupervised" and tgt is not None:
            reference, tgt, task = tgt, None, "clustering"
            reason += f" Modo no supervisado forzado: '{reference}' se usa solo como referencia (ARI)."
        if tgt is None and mode == "auto":
            warnings.warn(reason, NoTargetWarning, stacklevel=3)
            logger.warning(reason)
            bundle_warnings.append(reason)
        class_names = None
        if tgt is not None:
            df, class_names = self._prepare_target(df, tgt, task, bundle_warnings)
        excluded = {c for c in (tgt, reference) if c}
        features = [c for c in df.columns if c not in excluded]
        numeric, categorical = split_feature_types(df, features)
        if not features:
            raise InsufficientDataError("No quedan variables explicativas tras excluir el target.")
        return DatasetBundle(df=df, target=tgt, task=task, source=path, feature_names=features,
                             numeric_features=numeric, categorical_features=categorical,
                             class_names=class_names, dropped_columns=dropped,
                             warnings=bundle_warnings, target_reason=reason,
                             reference_target=reference)

    @staticmethod
    def _prepare_target(df: pd.DataFrame, tgt: str, task: Task,
                        bundle_warnings: list[str]) -> tuple[pd.DataFrame, list[str] | None]:
        n_null = int(df[tgt].isna().sum())
        if n_null:
            df = df[df[tgt].notna()].reset_index(drop=True)
            bundle_warnings.append(f"Se eliminaron {n_null} filas con target nulo.")
        if task != "classification":
            return df, None
        counts = df[tgt].value_counts()
        rare = counts[counts < 2].index.tolist()
        if rare:
            df = df[~df[tgt].isin(rare)].reset_index(drop=True)
            bundle_warnings.append(f"Se eliminaron clases con menos de 2 observaciones: {rare}.")
        if df[tgt].nunique() < 2:
            raise InsufficientDataError(
                f"El target '{tgt}' tiene una sola clase; no es posible clasificar.")
        values = df[tgt]
        if _is_integer_like(values):
            values = values.astype(int)
            df[tgt] = values
        else:
            df[tgt] = values.astype(str)
        class_names = [str(c) for c in np.sort(df[tgt].unique())]
        for w in bundle_warnings:
            logger.warning(w)
        return df, class_names
