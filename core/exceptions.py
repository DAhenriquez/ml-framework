"""Jerarquía de excepciones y advertencias propias de ml_framework.

Todas las excepciones esperables del sistema heredan de
:class:`MLFrameworkError`, lo que permite a la CLI capturarlas en un único
punto y devolver el código de salida 1 sin mostrar un traceback.
"""


class MLFrameworkError(Exception):
    """Error base de ml_framework."""


class DataLoadError(MLFrameworkError):
    """Error al leer o interpretar un archivo de datos."""


class UnsupportedFormatError(DataLoadError):
    """La extensión del archivo no está soportada."""


class EmptyDatasetError(DataLoadError):
    """El archivo no contiene filas o columnas útiles."""


class TargetError(MLFrameworkError):
    """Error relacionado con la variable objetivo."""


class TargetNotFoundError(TargetError):
    """La columna objetivo indicada por el usuario no existe."""


class InsufficientDataError(MLFrameworkError):
    """No hay datos suficientes (filas, clases) para continuar."""


class ModelNotFoundError(MLFrameworkError):
    """Se pidió un modelo que no está registrado."""


class ModelNotFittedError(MLFrameworkError):
    """Se intentó usar un modelo antes de ajustarlo."""


class NoTargetWarning(UserWarning):
    """Advertencia emitida al enrutar automáticamente hacia K-Means."""
