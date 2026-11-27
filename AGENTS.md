# AGENTS.md — reglas para agentes de IA en ml_framework

## Fuente de verdad
- La especificación está en docs/especificacion.pdf. Ante conflicto, prevalece
  la Parte I (enunciado) y luego las Partes II–IV.
- NO cambiar firmas públicas ni dataclasses de core/schemas.py sin instrucción explícita.

## Reglas de código
- Python 3.14+ (versión mínima soportada: las dependencias se fijaron con 3.14.7; ver requirements.txt
  y docs/desviaciones.md, sección 8), type hints en firmas públicas, docstrings estilo NumPy
  (Parameters/Returns/Raises).
- Rutas SOLO vía config.PROJECT_ROOT / DATA_DIR / REPORTS_DIR (pathlib). Prohibidas rutas absolutas.
- logging.getLogger(__name__); print solo en main.py.
- Errores esperables -> excepciones de core/exceptions.py con mensaje en español accionable.
- Respetar la tabla de importaciones permitidas (Parte II.5). evaluation/ no importa core.loader ni models.
- Modelos nuevos: clase en models/supervised/*.py con @register y metadatos
  (name, display_name, task, requires_scaling, param_grid, curve_param, slow).
- Estimadores propios heredan de sklearn BaseEstimator + Mixin, sin lógica en __init__
  (solo asignar parámetros) y con atributos ajustados terminados en "_".
- Gráficos SOLO mediante Visualizer._save (300 DPI, png+pdf, plt.close).
- Funciones <= 50 líneas; sin código duplicado; sin dependencias nuevas sin aprobación.

## Definición de terminado
- pytest pasa; la corrida E2E sobre data/ funciona; sin warnings nuevos no explicados.
- Commits pequeños con prefijo convencional (feat:, fix:, test:, docs:, refactor:).
