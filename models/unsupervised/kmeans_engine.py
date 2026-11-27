"""Motor no supervisado: K-Means propio, selección formal de K y auditoría.

- :class:`KMeansCustom`: algoritmo de Lloyd vectorizado con inicialización
  ``random`` o ``k-means++`` (Arthur y Vassilvitskii, 2007).
- :class:`KSelector`: barrido de K con inercia, silueta, Calinski-Harabasz y
  Davies-Bouldin; codo formal por Kneedle (Satopää et al., 2011) y regla de
  votación.
- :class:`KMeansEngine`: preprocesa, selecciona K, ajusta el modelo final,
  proyecta con PCA y construye perfiles por clúster.
"""
from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_samples, silhouette_score)

from core.preprocessor import Preprocessor
from core.schemas import ClusteringResult, DatasetBundle, RunConfig

logger = logging.getLogger(__name__)


def _sq_dist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Distancia euclidiana al cuadrado ``‖x‖² − 2x·μ + ‖μ‖²`` de forma ``(n, k)``."""
    d = (X ** 2).sum(1)[:, None] - 2.0 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d, 0.0)


class KMeansCustom(ClusterMixin, BaseEstimator):
    """K-Means (algoritmo de Lloyd) con inicialización aleatoria o k-means++.

    Parameters
    ----------
    n_clusters : int
    init : {"k-means++", "random"}
    n_init : int
        Reinicios; se conserva la solución de menor inercia.
    max_iter : int
    tol : float
        Convergencia cuando el desplazamiento total de centroides es menor a ``tol``.
    random_state : int or None

    Attributes
    ----------
    cluster_centers_ : ndarray (k, p)
    labels_ : ndarray (n,)
    inertia_ : float
        Suma de distancias al cuadrado de cada punto a su centroide.
    n_iter_ : int
    """

    def __init__(self, n_clusters: int = 8, init: str = "k-means++", n_init: int = 10,
                 max_iter: int = 300, tol: float = 1e-4, random_state: int | None = None) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _init_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, k = len(X), self.n_clusters
        if self.init == "random":
            return X[rng.choice(n, size=k, replace=False)].copy()
        centers = [X[rng.integers(n)]]
        d2 = _sq_dist(X, np.array(centers))[:, 0]
        for _ in range(1, k):
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
            centers.append(X[rng.choice(n, p=probs)])            # P(x) ∝ D(x)²
            d2 = np.minimum(d2, _sq_dist(X, centers[-1][None, :])[:, 0])
        return np.array(centers, dtype=float)

    def _lloyd(self, X: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
        for it in range(1, self.max_iter + 1):
            d = _sq_dist(X, centers)
            labels = d.argmin(1)
            new = centers.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members):
                    new[j] = members.mean(0)
                else:                                   # clúster vacío: punto más lejano
                    far = int(d[np.arange(len(X)), labels].argmax())
                    new[j] = X[far]
            shift = float(np.sqrt(((new - centers) ** 2).sum(1)).sum())
            centers = new
            if shift < self.tol:
                break
        d = _sq_dist(X, centers)
        labels = d.argmin(1)
        return centers, labels, float(d[np.arange(len(X)), labels].sum()), it

    def fit(self, X, y=None) -> "KMeansCustom":
        """Ajusta ``n_init`` veces y conserva la de menor inercia."""
        X = np.asarray(X, dtype=float)
        if self.n_clusters > len(X):
            raise ValueError(f"n_clusters={self.n_clusters} supera n={len(X)} observaciones.")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            sol = self._lloyd(X, self._init_centers(X, rng))
            if best is None or sol[2] < best[2]:
                best = sol
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X) -> np.ndarray:
        """Asigna cada punto al centroide más cercano."""
        return _sq_dist(np.asarray(X, dtype=float), self.cluster_centers_).argmin(1)

    def fit_predict(self, X, y=None, **kwargs) -> np.ndarray:
        """Ajusta y devuelve ``labels_``."""
        return self.fit(X).labels_


class KSelector:
    """Selección formal de K (patrón Strategy sobre ``strategy``).

    Parameters
    ----------
    k_min, k_max : int
        Rango del barrido (``k_max`` se acota a ``n − 1``).
    strategy : {"vote", "silhouette", "elbow"}
    random_state : int
    """

    def __init__(self, k_min: int = 2, k_max: int = 10, strategy: str = "vote",
                 random_state: int = 42) -> None:
        self.k_min = k_min
        self.k_max = k_max
        self.strategy = strategy
        self.random_state = random_state

    def sweep(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Calcula inercia, silueta, CH y DB para cada K del rango."""
        k_max = min(self.k_max, len(X) - 1)
        ks = np.arange(self.k_min, k_max + 1)
        if ks.size == 0:
            raise ValueError("Rango de K vacío: revise --k-min/--k-max y el tamaño del dataset.")
        out = {"k": ks, "inertia": [], "silhouette": [], "ch": [], "db": []}
        for k in ks:
            km = KMeansCustom(n_clusters=int(k), random_state=self.random_state).fit(X)
            out["inertia"].append(km.inertia_)
            out["silhouette"].append(silhouette_score(X, km.labels_))
            out["ch"].append(calinski_harabasz_score(X, km.labels_))
            out["db"].append(davies_bouldin_score(X, km.labels_))
            logger.debug("K=%d inercia=%.3f silueta=%.3f", k, km.inertia_, out["silhouette"][-1])
        return {key: np.asarray(v, dtype=float) if key != "k" else v for key, v in out.items()}

    @staticmethod
    def kneedle(ks: np.ndarray, inertia: np.ndarray) -> tuple[int, bool]:
        """Codo por Kneedle (distancia máxima a la cuerda).

        Notes
        -----
        Con ``x̃ = (K − Kmin)/(Kmax − Kmin)`` e ``ỹ = (I − Imin)/(Imax − Imin)``,
        la cuerda de una curva decreciente y convexa es ``ỹ = 1 − x̃``; el codo es
        ``argmax_K (1 − x̃ − ỹ)``. Si el máximo es ≤ 0 no hay codo claro.

        Returns
        -------
        (k_codo, encontrado)
        """
        if len(ks) < 3 or np.ptp(inertia) == 0:
            return int(ks[0]), False
        x = (ks - ks.min()) / (ks.max() - ks.min())
        y = (inertia - inertia.min()) / (inertia.max() - inertia.min())
        diff = 1.0 - x - y
        i = int(np.argmax(diff))
        return int(ks[i]), bool(diff[i] > 0)

    # (clave del barrido, nombre en la explicación, sujeto de la frase, maximizar)
    CRITERIA = (("silhouette", "silueta máx.", "La silueta", True),
                ("ch", "Calinski-Harabasz máx.", "El índice de Calinski-Harabasz", True),
                ("db", "Davies-Bouldin mín.", "El índice de Davies-Bouldin", False))

    def select(self, sweep: dict[str, np.ndarray]) -> tuple[int, int, bool, str]:
        """Aplica la estrategia y devuelve ``(best_k, elbow_k, codo_encontrado, explicación)``.

        Notes
        -----
        Regla de borde: un criterio cuyo óptimo cae en el K máximo del barrido
        podría seguir mejorando fuera del rango, así que se excluye de la votación
        con una advertencia. Un óptimo en ``k_min`` solo se excluye si
        ``k_min > 2``: con ``k_min = 2`` el óptimo en K=2 es válido, porque K=1 no
        está definido para la silueta ni para Calinski-Harabasz. Si ningún
        criterio de calidad tiene un óptimo válido se usa el codo (o, sin codo
        claro, la silueta). Un empate se resuelve por la mayor silueta promedio
        en los K empatados.

        La explicación tiene una línea de regla y luego una línea por detalle:
        ``Votaron: ...``, ``Excluidos: ...``, ``Empate: ...`` y ``Aviso: ...``.
        """
        ks = sweep["k"]
        elbow_k, found = self.kneedle(ks, sweep["inertia"])
        opts = {label: (int(ks[np.argmax(sweep[key]) if hi else np.argmin(sweep[key])]), subj)
                for key, label, subj, hi in self.CRITERIA}
        sil_k = opts["silueta máx."][0]
        if self.strategy == "silhouette" or (self.strategy == "elbow" and not found):
            elbow_txt = f"K_codo={elbow_k}" if found else "sin codo claro"
            notes = ([self._edge_note(sil_k, "La silueta", ks, excluded=False)]
                     if self._at_edge(sil_k, ks) else [])
            return sil_k, elbow_k, found, self._explain(
                f"Estrategia silueta: K={sil_k} maximiza la silueta ({elbow_txt}).", [], notes)
        if self.strategy == "elbow":
            return elbow_k, elbow_k, found, f"Estrategia codo: K={elbow_k} por Kneedle."
        return self._vote(sweep, opts, elbow_k, found)

    def _vote(self, sweep, opts: dict[str, tuple[int, str]], elbow_k: int,
              found: bool) -> tuple[int, int, bool, str]:
        """Votación con exclusión por borde y desempate por silueta promedio."""
        ks = sweep["k"]
        voters = {"codo (Kneedle)": elbow_k} if found else {}
        excluded = [] if found else ["codo (Kneedle) (sin codo claro)"]
        notes = []
        for label, (k, subj) in opts.items():
            if self._at_edge(k, ks):
                side = "superior" if k == int(ks[-1]) else "inferior"
                excluded.append(f"{label} (K={k}, borde {side} del rango)")
                notes.append(self._edge_note(k, subj, ks, excluded=True))
            else:
                voters[label] = k
        details = [f"Votaron: {', '.join(f'{n}={k}' for n, k in voters.items()) or 'ninguno'}.",
                   f"Excluidos: {', '.join(excluded) or 'ninguno'}."]
        if not set(voters) - {"codo (Kneedle)"}:
            best, msg = self._fallback(sweep, elbow_k, found)
            return best, elbow_k, found, self._explain(f"Votación sin criterios válidos: K={best}.",
                                                       details, [*notes, msg])
        votes = Counter(voters.values())
        top = max(votes.values())
        winners = sorted(k for k, c in votes.items() if c == top)
        sil = dict(zip(ks.tolist(), sweep["silhouette"]))
        best = max(winners, key=lambda k: (sil[k], -k))
        if len(winners) > 1:
            tied = ", ".join(f"K={k} (silueta {sil[k]:.3f})" for k in winners)
            details.append(f"Empate a {top} voto(s) entre {tied}; gana K={best} por mayor silueta promedio.")
        head = f"Votación: K={best} con {votes[best]} de {len(voters)} voto(s)."
        return best, elbow_k, found, self._explain(head, details, notes)

    def _fallback(self, sweep, elbow_k: int, found: bool) -> tuple[int, str]:
        """Ningún criterio de calidad válido: codo, o silueta si no hay codo."""
        if found:
            best, how = elbow_k, f"se usa el codo (Kneedle), K={elbow_k}"
        else:
            best = int(sweep["k"][np.argmax(sweep["silhouette"])])
            how = f"no hay codo claro y se usa la silueta, K={best}"
        return best, (f"Ningún criterio de calidad tiene un óptimo válido en "
                      f"[{self.k_min}, {self.k_max}]; {how}. Revise el rango de K.")

    @staticmethod
    def _explain(head: str, details: list[str], notes: list[str]) -> str:
        """Une la regla, los detalles y los avisos (estos también van al log)."""
        for n in notes:
            logger.warning(n)
        return "\n".join([head, *details, *(f"Aviso: {n}" for n in notes)])

    @staticmethod
    def _at_edge(k: int, ks: np.ndarray) -> bool:
        """Óptimo en el K máximo del barrido, o en el mínimo si este es mayor que 2."""
        return k == int(ks[-1]) or (k == int(ks[0]) and k > 2)

    @staticmethod
    def _edge_note(k: int, subject: str, ks: np.ndarray, excluded: bool) -> str:
        """Advertencia de óptimo en el borde del rango de K."""
        tail = "se excluye de la votación" if excluded else "el óptimo podría estar fuera del rango"
        if k == int(ks[-1]):
            return f"{subject} mejora hasta K={k} (borde del rango); {tail}. Considere ampliar --k-max."
        return (f"{subject} alcanza su óptimo en K={k} (borde inferior del rango); {tail}. "
                f"Considere reducir --k-min.")


class KMeansEngine:
    """Auditoría completa de particionamiento K-Means.

    Parameters
    ----------
    cfg : RunConfig
    """

    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def run(self, bundle: DatasetBundle) -> ClusteringResult:
        """Preprocesa, selecciona K, ajusta, proyecta con PCA y perfila.

        Notes
        -----
        Sin target no existe conjunto de prueba: ajustar imputación y escalado
        sobre todos los datos es correcto, porque no hay información de
        evaluación que pueda filtrarse.
        """
        X_raw = bundle.df[bundle.feature_names]
        prep = Preprocessor(bundle.numeric_features, bundle.categorical_features).build(True)
        X = np.asarray(prep.fit_transform(X_raw), dtype=float)
        selector = KSelector(self.cfg.k_min, self.cfg.k_max, self.cfg.k_strategy, self.cfg.seed)
        sw = selector.sweep(X)
        best_k, elbow_k, found, rule = selector.select(sw)
        for line in rule.splitlines():
            if not line.startswith("Aviso:"):   # los avisos ya se registraron como WARNING
                logger.info(line)
        final = KMeansCustom(n_clusters=best_k, random_state=self.cfg.seed).fit(X)
        pca = PCA(n_components=2, random_state=self.cfg.seed).fit(X)
        ev = pca.explained_variance_ratio_
        return ClusteringResult(
            k_values=sw["k"], inertia=sw["inertia"], silhouette=sw["silhouette"],
            calinski_harabasz=sw["ch"], davies_bouldin=sw["db"], elbow_k=elbow_k, best_k=best_k,
            selection_rule=rule, labels=final.labels_, silhouette_samples=silhouette_samples(X, final.labels_),
            X_pca=pca.transform(X), centroids_pca=pca.transform(final.cluster_centers_),
            explained_variance=(float(ev[0]), float(ev[1]) if len(ev) > 1 else 0.0),
            cluster_profiles=self._profiles(bundle, final.labels_),
            inertia_init_comparison=self._compare_inits(X, best_k),
            reference_ari=self._ari(bundle, final.labels_), elbow_found=found,
        )

    def _compare_inits(self, X: np.ndarray, k: int) -> dict[str, float]:
        """Inercia final con ``init='random'`` vs ``'k-means++'`` (una sola inicialización cada una)."""
        out = {}
        for init in ("random", "k-means++"):
            vals = [KMeansCustom(n_clusters=k, init=init, n_init=1, random_state=self.cfg.seed + r)
                    .fit(X).inertia_ for r in range(10)]
            out[init] = float(np.mean(vals))
        return out

    @staticmethod
    def _profiles(bundle: DatasetBundle, labels: np.ndarray) -> pd.DataFrame:
        df = bundle.df[bundle.numeric_features].copy()
        df["cluster"] = labels
        prof = df.groupby("cluster").mean()
        prof["n"] = pd.Series(labels).value_counts().sort_index()
        return prof

    @staticmethod
    def _ari(bundle: DatasetBundle, labels: np.ndarray) -> float | None:
        if not bundle.reference_target:
            return None
        ref = bundle.df[bundle.reference_target]
        mask = ref.notna().to_numpy()
        return float(adjusted_rand_score(ref[mask].astype(str), labels[mask]))
