# Desviaciones respecto de la especificación

Este documento complementa [`especificacion.pdf`](especificacion.pdf). Registra cada
cambio de la implementación respecto de la especificación, con el archivo, el motivo y la
firma afectada. Ningún cambio elimina ni renombra algo de la especificación: todos son
agregados con valor por defecto, o reglas más estrictas.

## 1. Campos nuevos en los contratos (`core/schemas.py`)

Todos tienen valor por defecto, así que el código escrito contra la especificación sigue
funcionando.

| Dataclass | Campo | Motivo |
|---|---|---|
| `DatasetBundle` | `target_reason: str = ""` | Explicación textual de `TargetDetector.detect`. La CLI la muestra destacada y `summary.md` la registra. |
| `DatasetBundle` | `reference_target: str \| None = None` | Con `--mode unsupervised` el target detectado no entra a K-Means, pero se conserva para calcular el ARI. |
| `EDAReport` | `numeric_data`, `target_name`, `target_values`, `target_is_continuous` | El `Visualizer` no importa `core.loader` (regla II.5). Recibe en el reporte los datos que necesita para histogramas, boxplots y la distribución del target. |
| `CurveData` | `best_x: float \| None = None`, `note: str = ""` | Marcar el hiperparámetro elegido en la curva de validación y anotar sustituciones (p. ej. `None` → 2 × máx.). |
| `ModelResult` | `notes: list[str]` | Avisos por modelo (submuestreo de modelos lentos, folds reducidos). |
| `ClusteringResult` | `metrics: dict`, `elbow_found: bool = True` | Métricas del K final y si Kneedle encontró un codo claro. |

## 2. `Pipeline`: callback `on_bundle` y método `preview` (`core/pipeline.py`)

```python
class Pipeline:
    def __init__(self, on_bundle: Callable[[DatasetBundle], None] | None = None) -> None
    def preview(self, cfg: RunConfig) -> DatasetBundle
```

- **`on_bundle`**: se invoca después de cargar y detectar el target y antes del EDA.
  `main.py` lo usa para imprimir la decisión de target (`print_target_banner`) sin que
  `Pipeline` use `print`, porque la especificación reserva `print` para `main.py`.
  Con `None`, el comportamiento es el de la especificación.
- **`preview`**: carga los datos y detecta el target sin entrenar. El modo interactivo de
  `main.py` lo usa para mostrar la decisión y pedir confirmación (s/n) antes de la corrida.

## 3. Importaciones de `main.py`

`main.py` importa `MLFrameworkError` directamente de `core.exceptions`, además de
`core.pipeline`, `core.schemas`, `models.registry` y `config`:

```python
from core.exceptions import MLFrameworkError
from core.pipeline import Pipeline
```

Motivo: `main.py` necesita capturar los errores esperables para devolver el código de
salida 1. Una versión anterior reexportaba la excepción a través de `core.pipeline`. Eso
acoplaba la fachada a algo que no le corresponde y se revirtió.

## 4. Regla de borde en la selección de K (`models/unsupervised/kmeans_engine.py`)

```python
class KSelector:
    CRITERIA: tuple[tuple[str, str, str, bool], ...]
    def select(self, sweep: dict[str, np.ndarray]) -> tuple[int, int, bool, str]   # firma sin cambios
```

- Con `strategy="vote"` votan el codo de Kneedle, la silueta máxima, el índice de
  Calinski-Harabasz máximo y el de Davies-Bouldin mínimo. Un criterio se **excluye de la
  votación** cuando su óptimo cae en un borde del rango:
  - **Borde superior:** se excluye siempre que el óptimo cae en el K máximo del barrido
    (`k_max`, acotado a n − 1). El criterio podría seguir mejorando fuera del rango.
  - **Borde inferior:** se excluye solo si `k_min > 2`. Con `k_min = 2`, un óptimo en K=2
    es válido, porque K=1 no está definido para la silueta ni para Calinski-Harabasz.
  - Cada exclusión emite una advertencia, por ejemplo: *"La silueta mejora hasta K=10
    (borde del rango); se excluye de la votación. Considere ampliar --k-max."*
- Si ningún criterio de calidad (silueta, CH, DB) tiene un óptimo válido, se usa el codo
  (o la silueta, si no hay codo claro) y se advierte.
- **Desempate:** entre los K empatados gana el de mayor silueta promedio
  (`silhouette_score`) en ese K, y si persiste el empate, el K menor. No se usa el argmax
  global de la silueta, que puede estar excluido.
- Con `strategy="silhouette"` no se descarta nada, porque el usuario eligió ese
  criterio. Pero un óptimo en el borde, según la misma definición, se advierte.
- **Formato de `ClusteringResult.selection_rule`:** primero una línea con la regla
  (`Votación: K=4 con 2 de 3 voto(s).`). Luego, una línea por detalle:
  - `Votaron: codo (Kneedle)=4, silueta máx.=4, ...`
  - `Excluidos: Davies-Bouldin mín. (K=10, borde superior del rango).` (o `ninguno`; un
    codo poco claro también figura como excluido)
  - `Empate a 1 voto(s) entre K=3 (silueta 0.250), K=4 (silueta 0.244); gana K=3 por
    mayor silueta promedio.` (solo si hay empate)
  - `Aviso: ...` por cada exclusión o caída al codo. Los avisos se escriben también en el
    log con nivel WARNING.

  `summary.md` muestra la primera línea en **Regla** y el resto como sub-viñetas (los
  avisos con ⚠). El resumen de consola imprime las mismas líneas con sangría.

Motivo: con `Mall_Customers.csv`, la silueta y Davies-Bouldin mejoran hasta K=10, el
límite del rango, y la votación original elegía K=10 aunque el codo indicaba K=4.

Historial: una primera versión de esta regla también excluía los óptimos en `k_min = 2`.
Eso descartaba sistemáticamente a Calinski-Harabasz, que suele ser máximo en K=2, aunque
K=2 sea un valor legítimo. Se corrigió para excluir el borde inferior solo cuando
`k_min > 2`.

## 5. Configuración de estilo (`pyproject.toml`, archivo nuevo)

```toml
[tool.ruff]
line-length = 100
target-version = "py314"

[tool.pylint.format]
max-line-length = 100
```

Solo se agrega la configuración. El repositorio todavía no está formateado: hoy hay
líneas de más de 100 caracteres. El formateo va en un commit aparte, antes de la entrega.
`pyproject.toml` no tiene sección `[project]`, así que no declara `requires-python`. La
versión mínima se documenta en `requirements.txt`, el README y `target-version` (sección 8).

## 6. Detección de tipos compatible con pandas 3 (`core/dtypes.py`, módulo nuevo)

```python
def is_categorical_series(s: pd.Series) -> bool
def is_numeric_series(s: pd.Series) -> bool
def split_feature_types(df: pd.DataFrame, columns: list[str] | None = None) -> tuple[list[str], list[str]]
```

pandas 3 lee el texto con el dtype `str` (`StringDtype`) y no con `object`. Por eso
`dtype == object` deja de reconocer columnas de texto. Toda la detección de
numéricas/categóricas (`DataLoader`, `TargetDetector`, `EDAAnalyzer`, `SupervisedEngine`)
usa ahora estas funciones, basadas en `is_string_dtype`, `is_object_dtype`,
`CategoricalDtype`, `is_bool_dtype` y `select_dtypes(include=["object", "string",
"category", "bool"])`. El módulo solo depende de pandas, así que no altera la tabla de
importaciones. Lo puede importar cualquier capa.

`Preprocessor` agrega un constructor alternativo que infiere los tipos con la misma
función. El constructor de la especificación no cambia:

```python
@classmethod
def from_frame(cls, df: pd.DataFrame, columns: list[str] | None = None) -> Preprocessor
```

## 7. Otros detalles de implementación

- **Nudos de MARS** (`models/supervised/spline_models.py`): además de los cuantiles, el
  mínimo de cada variable es un nudo candidato. Así entra un término lineal, y las
  variables binarias (one-hot), que no tienen nudos interiores, pueden ingresar al modelo.
- **Superficie de decisión** (`models/supervised/engine.py`): el PCA 2D se ajusta sobre
  datos estandarizados (`StandardScaler` + `PCA`). Así una variable de gran escala no
  domina la proyección en modelos que no escalan.
- **Python**: ver la sección 8.

## 8. Versión de Python y dependencias de desarrollo

**Versión mínima: Python 3.14.** La especificación pide Python 3.11/3.12. Las dependencias
se fijaron con Python 3.14.7, la versión del `.venv` según `pyvenv.cfg`, en Windows 11.
Varias de esas versiones (numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1) no se probaron
con 3.11 ni 3.12. Por eso 3.14 es la versión mínima soportada. Está alineada en:

| Lugar | Valor |
|---|---|
| `requirements.txt`, primera línea | `# Versiones fijadas con Python 3.14.7 (...). Versión mínima soportada: Python 3.14.` |
| `pyproject.toml`, `[tool.ruff]` | `target-version = "py314"` |
| `README.md`, sección Requisitos | "Python 3.14 o superior" |
| `AGENTS.md`, reglas de código | "Python 3.14+" |
| `pyproject.toml`, `requires-python` | no aplica: no hay sección `[project]` |

`AGENTS.md` (reglas de código) también dice "Python 3.14+".

**Dependencias de desarrollo (`requirements-dev.txt`, archivo nuevo).** La especificación
pide un único `requirements.txt`. Ahora se separan:

- `requirements.txt`: solo dependencias de ejecución. Se quitaron `pytest==9.2.0` y
  `pylint==4.1.4`.
- `requirements-dev.txt`: empieza con `-r requirements.txt` y agrega `pylint==4.1.4`,
  `pytest==9.2.0` y `ruff==0.17.6`.

Para desarrollar y correr las pruebas: `pip install -r requirements-dev.txt`. `ruff` es una
dependencia nueva, aprobada para el formateo previo a la entrega.
