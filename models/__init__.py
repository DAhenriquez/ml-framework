"""Modelos de ml_framework.

Importa los submódulos de modelos supervisados para que los decoradores
``@register`` pueblen ``MODEL_REGISTRY`` al importar el paquete.
"""
from models.supervised import linear_models, prototype_models, spline_models, tree_models  # noqa: F401
