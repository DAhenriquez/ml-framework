"""Registro de modelos (patrón Registry + Factory).

Agregar un modelo nuevo consiste en definir una subclase de
:class:`models.base.BaseModel` decorada con :func:`register`; ni
``main.py`` ni el ``Pipeline`` necesitan cambios.
"""
from __future__ import annotations

import logging
import warnings

from core.exceptions import ModelNotFoundError
from models.base import BaseModel

logger = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, type[BaseModel]] = {}


def register(cls: type[BaseModel]) -> type[BaseModel]:
    """Decorador que agrega una clase de modelo al registro.

    Parameters
    ----------
    cls : type[BaseModel]
        Clase a registrar; se indexa por ``cls.name``.

    Returns
    -------
    type[BaseModel]
        La misma clase (uso como decorador).
    """
    MODEL_REGISTRY[cls.name] = cls
    return cls


def get_models(task: str, names: list[str] | None = None) -> list[type[BaseModel]]:
    """Devuelve las clases de modelo compatibles con una tarea.

    Parameters
    ----------
    task : str
        ``"classification"`` o ``"regression"``.
    names : list of str, optional
        Subconjunto pedido por el usuario. ``None`` = todos los compatibles.

    Returns
    -------
    list of type[BaseModel]

    Raises
    ------
    ModelNotFoundError
        Si algún nombre no está registrado.
    """
    if names is None:
        return [cls for cls in MODEL_REGISTRY.values() if cls.supports(task)]
    unknown = [n for n in names if n not in MODEL_REGISTRY]
    if unknown:
        raise ModelNotFoundError(
            f"Modelos no registrados: {unknown}. Disponibles: {sorted(MODEL_REGISTRY)}. "
            "Use --list-models para ver el detalle."
        )
    selected = []
    for n in names:
        cls = MODEL_REGISTRY[n]
        if cls.supports(task):
            selected.append(cls)
        else:
            msg = f"El modelo '{n}' no soporta la tarea '{task}' y se omite."
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
    return selected


def describe_models() -> list[dict[str, str]]:
    """Resumen tabular del registro (para ``--list-models``)."""
    rows = []
    for name, cls in sorted(MODEL_REGISTRY.items()):
        rows.append({
            "name": name,
            "display_name": cls.display_name,
            "tasks": ", ".join(sorted(cls.task)),
            "scaling": "sí" if cls.requires_scaling else "no",
            "slow": "sí" if cls.slow else "no",
        })
    return rows
