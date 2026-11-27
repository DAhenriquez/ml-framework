"""Configuración global de ml_framework.

Centraliza rutas (relativas al proyecto, vía pathlib), parámetros gráficos,
semilla y umbrales usados por los distintos módulos. Este módulo NO importa
ningún otro módulo interno.

Notes
-----
Cambiar un umbral (p. ej. ``HIGH_CORR_THRESHOLD`` o ``DPI``) es una
modificación de una sola línea que afecta a todo el sistema.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEED = 42
DPI = 300
FIG_FORMATS = ("png", "pdf")
ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")
SUPPORTED_EXTENSIONS = (".csv", ".txt", ".dat", ".tsv", ".tab", ".parquet")

TARGET_NAME_HINTS = ("target", "label", "labels", "class", "clase", "y",
                     "objetivo", "etiqueta", "category", "categoria", "outcome")
MAX_CLASSES = 20          # máx. clases si el target lo da el usuario o un nombre típico
MAX_CODE_CLASSES = 10     # máx. clases para inferir un target ENTERO solo por posición
MAX_CLASS_RATIO = 0.05    # nunique / n_filas máximo para considerar una columna como clase
MIN_ROWS = 10             # filas mínimas para operar
FREE_TEXT_RATIO = 0.5     # cardinalidad relativa sobre la cual una columna texto es "texto libre"
DECIMAL_COMMA_RATIO = 0.95

HIGH_CORR_THRESHOLD = 0.85
VIF_THRESHOLD = 10.0
NEAR_CONSTANT_RATIO = 0.95   # % del valor más frecuente para "casi constante"
SKEW_THRESHOLD = 1.0
MAX_HEATMAP_VARS = 25        # sobre esto: top-25 por varianza y sin anotar
ANNOTATE_MAX_VARS = 15
MAX_ONEHOT_CATEGORIES = 20
SLOW_MODEL_MAX_ROWS = 3000   # DANN/MARS se submuestrean sobre este tamaño (con aviso)

LEARNING_CURVE_POINTS = 8
DECISION_GRID_SIZE = 300
NONE_PARAM_SURROGATE = 1000  # None en el eje de la curva de validación si no hay valores finitos
                             # (si los hay, se usa 2 × el mayor valor finito)
