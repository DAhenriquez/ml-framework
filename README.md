# ml_framework

Plataforma modular de Machine Learning en Python (POO) que ingiere cualquier dataset
tabular (CSV, TSV o Parquet), ejecuta un EDA automático, preprocesa sin fuga de datos y
enruta de forma autónoma hacia **10 modelos supervisados** (con búsqueda de
hiperparámetros por validación cruzada) o hacia un **motor K-Means** con selección
formal de K. Todas las figuras se guardan a 300 DPI en PNG y PDF.

La especificación completa está en [`docs/especificacion.pdf`](docs/especificacion.pdf).
Los cambios respecto de ella se documentan en [`docs/desviaciones.md`](docs/desviaciones.md).

## Requisitos

- **Python 3.14 o superior.** Es la versión mínima soportada: las dependencias se fijaron
  y probaron con Python 3.14.7 en Windows 11, como indica la primera línea de
  `requirements.txt`. La especificación pide 3.11/3.12, pero el proyecto no se probó con
  esas versiones (ver [`docs/desviaciones.md`](docs/desviaciones.md)).
- `requirements.txt`: dependencias de ejecución con versiones fijas (numpy, pandas,
  scipy, scikit-learn, matplotlib, seaborn, pyarrow, joblib y pillow).
- `requirements-dev.txt`: incluye `requirements.txt` y agrega pytest, pylint y ruff,
  también con versiones fijas.

## Instalación paso a paso

```bash
git clone <url-del-repositorio> ml_framework
cd ml_framework
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Instalación para desarrollo** (pruebas, pylint y ruff), con el entorno ya activado:

```bash
pip install -r requirements-dev.txt
```

## Datasets

Los datasets originales están versionados en `data/raw/` para que la demo funcione sin
internet:

| Archivo | Fuente | Tarea |
|---|---|---|
| `heart.csv` | Kaggle `fedesoriano/heart-failure-prediction` (918 × 12) | Clasificación binaria (`HeartDisease`) |
| `students_dropout.csv` | UCI id 697 *Predict Students' Dropout and Academic Success* (4424 × 37, sep `;`) | Multiclase (`Target`) |
| `insurance.csv` | Kaggle `mirichoi0218/insurance` (1338 × 7) | Regresión (`--target charges`) |
| `Mall_Customers.csv` | Kaggle `vjchoudhary7/customer-segmentation-tutorial-in-python` (200 × 5) | No supervisado |
| `CC_GENERAL.csv` | Kaggle `arjunbhasin2013/ccdata` (8950 × 18) | No supervisado |

Revisen la licencia de cada dataset en su página de origen y cítenla en el informe.
Para volver a descargarlos con la CLI de Kaggle (requiere `~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d fedesoriano/heart-failure-prediction -p data/raw --unzip
kaggle datasets download -d mirichoi0218/insurance -p data/raw --unzip
kaggle datasets download -d vjchoudhary7/customer-segmentation-tutorial-in-python -p data/raw --unzip
kaggle datasets download -d arjunbhasin2013/ccdata -p data/raw --unzip
# UCI: descargar el .zip de archive.ics.uci.edu/dataset/697 y guardar data.csv
#      como data/raw/students_dropout.csv
```

Las variantes de formato que prueban el lector se generan con:

```bash
python scripts/prepare_datasets.py
```

| Archivo generado | Qué ejercita |
|---|---|
| `data/insurance.tsv` | Lectura TSV |
| `data/cc_general.parquet` | Lectura Parquet y enrutamiento a K-Means |
| `data/heart_latin1.csv` | Codificación latin-1, separador `;`, coma decimal y nombres con tildes |

## Uso

```bash
python main.py --data data/raw/heart.csv                      # auto: HeartDisease (binaria)
python main.py --data data/raw/students_dropout.csv           # sep ';', target "Target" (3 clases)
python main.py --data data/raw/Mall_Customers.csv             # sin target -> K-Means
python main.py --data data/insurance.tsv --target charges --models ridge,lasso,mars,gam
python main.py --data data/cc_general.parquet --k-min 2 --k-max 12 --k-strategy vote
python main.py --data data/raw/heart.csv --mode unsupervised  # K-Means + ARI contra HeartDisease
python main.py --list-models
python main.py                                                # modo interactivo
```

| Argumento | Defecto | Descripción |
|---|---|---|
| `--data` | — | Archivo CSV/TSV/Parquet (relativo al directorio actual, a `data/` o a `data/raw/`) |
| `--target` | auto | Columna objetivo; si se omite se detecta automáticamente |
| `--mode` | `auto` | `auto`, `supervised` o `unsupervised` |
| `--models` | todos | Subconjunto separado por comas (ver `--list-models`) |
| `--test-size` | 0.2 | Proporción de prueba |
| `--cv` | 5 | Folds de validación cruzada |
| `--k-min`, `--k-max` | 2, 10 | Rango de K |
| `--k-strategy` | `vote` | `vote`, `silhouette` o `elbow` |
| `--seed` | 42 | Semilla global |
| `--output` | `reports/` | Carpeta base de salida |
| `--no-eda` | — | Omite el EDA |
| `-v`, `--verbose` | — | Log DEBUG y traceback completo |

Códigos de salida: `0` éxito, `1` error de datos, `2` error de uso.

**Decisión de target.** Antes de entrenar, la CLI muestra de forma destacada qué columna
se tomó como target y por qué. La regla de posición (última columna categórica o con
códigos de clase 0/1/2…) es ambigua por naturaleza. Si la columna elegida no es la
etiqueta, vuelva a ejecutar con `--mode unsupervised` o con `--target <columna>`. En el
modo interactivo la decisión se confirma con s/n.

**Selección de K.** Con `--k-strategy vote` votan el codo (Kneedle), la silueta máxima,
Calinski-Harabasz máximo y Davies-Bouldin mínimo. Un criterio cuyo óptimo cae en
`--k-max` se excluye de la votación con un aviso, porque podría seguir mejorando fuera del
rango. Un óptimo en `--k-min` se excluye solo si `--k-min` es mayor que 2, porque K=2 es
un óptimo válido. Un empate se resuelve por la mayor silueta promedio. Si ningún criterio
tiene un óptimo válido se usa el codo. La regla, los votos, las exclusiones y el desempate
aparecen en la consola, en `run.log` y en `summary.md`.

## Arquitectura

```
main.py (CLI) ──► core/pipeline.py · Pipeline (fachada: coordina, no calcula)
                     │
                     ├─► core/loader.py · DataLoader + TargetDetector ──► DatasetBundle
                     ├─► core/eda.py · EDAAnalyzer ──► EDAReport
                     │
                     ├─ ¿task == clustering? ── no ──► models/supervised/engine.py · SupervisedEngine
                     │                                   (Preprocessor + registro + GridSearchCV)
                     │                        └─ sí ──► models/unsupervised/kmeans_engine.py · KMeansEngine
                     │                                   (Preprocessor + KMeansCustom + KSelector)
                     │
                     └─► evaluation/ · MetricsCalculator + Visualizer + ReportWriter
                                      ──► reports/<dataset>_<YYYYmmdd_HHMMSS>/
```

| Módulo | Responsabilidad |
|---|---|
| `config.py` | Rutas `pathlib`, DPI, semilla y umbrales |
| `core/schemas.py` | Dataclasses de intercambio (contratos entre capas) |
| `core/exceptions.py` | Jerarquía `MLFrameworkError` y `NoTargetWarning` |
| `core/loader.py` | Lectura tolerante, limpieza, descarte de ID/fechas/texto libre, detección de target |
| `core/eda.py` | Faltantes, cardinalidad, asimetría, IQR, covarianza, Pearson/Spearman, VIF |
| `core/preprocessor.py` | `ColumnTransformer` condicional (imputación, escalado, one-hot) |
| `core/pipeline.py` | Fachada y enrutamiento |
| `models/base.py` | `BaseModel` (ABC, Template Method) |
| `models/registry.py` | `@register`, `get_models` (Registry + Factory) |
| `models/supervised/*.py` | Logística, Ridge, Lasso, CART, Random Forest, MARS, GAM, k-NN, LVQ1 y DANN |
| `models/supervised/engine.py` | Split, CV estratificada, grid search, curvas, superficie de decisión |
| `models/unsupervised/kmeans_engine.py` | `KMeansCustom` (Lloyd + k-means++), `KSelector` (Kneedle + votación), `KMeansEngine` |
| `evaluation/metrics.py` | Métricas validadas contra su rango teórico |
| `evaluation/visualizer.py` | Todas las figuras (`PlotStyle`, `Visualizer._save`) |
| `evaluation/report_writer.py` | `metrics.json` y `summary.md` |

MARS, GAM, LVQ1, DANN y K-Means están implementados en NumPy y son compatibles con
scikit-learn (`BaseEstimator` + `Mixin`), así que entran sin adaptadores en `Pipeline`,
`GridSearchCV`, `learning_curve` y `validation_curve`. El preprocesador vive dentro del
pipeline que recibe la validación cruzada, así que se reajusta en cada fold y nunca ve el
conjunto de prueba. DANN y MARS (`slow = True`) se submuestrean de forma estratificada a
3000 filas para la búsqueda en grilla cuando el entrenamiento es mayor.

## Cómo agregar un modelo

Basta una clase con `@register`; ni `main.py` ni `Pipeline` cambian:

```python
# models/supervised/linear_models.py
from sklearn.svm import SVC

@register
class SVMModel(BaseModel):
    name = "svm"
    display_name = "SVM (RBF)"
    task = frozenset({"classification"})
    requires_scaling = True
    param_grid = {"C": [0.1, 1, 10], "gamma": ["scale", 0.1]}
    curve_param = "C"

    def build_estimator(self):
        return SVC(probability=True)
```

## Carpeta de reportes

Cada corrida crea `reports/<dataset>_<timestamp>/` con:

- `run.log`: log completo de la corrida.
- `metrics.json`: todas las métricas, hiperparámetros y puntajes de CV.
- `summary.md`: decisión de target, columnas descartadas, hallazgos del EDA, ranking de
  modelos o resumen de K-Means, y la lista de figuras.
- `eda/`: faltantes, covarianza, Pearson, Spearman, distribuciones, boxplots IQR, pares
  multicolineales, VIF y target.
- `supervised/<modelo>/`: matriz de confusión, ROC, PR, curvas de aprendizaje y de
  validación, importancias y superficie de decisión (clasificación); real vs. predicho y
  residuos (regresión).
- `comparison/`: ROC, PR y métricas comparadas entre modelos.
- `unsupervised/`: codo, índices por K, siluetas, clústeres en PCA y perfiles.

## Pruebas

Requieren las dependencias de desarrollo (`pip install -r requirements-dev.txt`):

```bash
python -m pytest
python -m pylint core models evaluation main.py config.py
python -m ruff check .
```

`ruff` y `pylint` leen su configuración (largo de línea 100, Python 3.14) de
`pyproject.toml`.

## Autor 

- Diego Henríquez Núñez
"# ml-framework" 
