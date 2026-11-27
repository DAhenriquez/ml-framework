"""Pruebas del motor K-Means (Parte IV.4)."""
from __future__ import annotations

import numpy as np

from models.unsupervised.kmeans_engine import KMeansCustom, KSelector


def _blobs(seed: int = 0) -> np.ndarray:
    """Cuatro grupos bien separados (solo para pruebas)."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]])
    return np.vstack([rng.normal(c, 0.7, (50, 2)) for c in centers])


def test_vote_selects_four():
    sel = KSelector(2, 8, "vote", 0)
    best, *_ = sel.select(sel.sweep(_blobs()))
    assert best == 4


def test_kmeanspp_not_worse_than_random():
    X = _blobs(1)
    def mean_inertia(init):
        return np.mean([KMeansCustom(4, init=init, n_init=1, random_state=s).fit(X).inertia_
                        for s in range(15)])
    assert mean_inertia("k-means++") <= mean_inertia("random") + 1e-9


def test_kneedle_on_synthetic_curve():
    ks = np.arange(1, 11)
    inertia = np.array([100, 40, 15, 12, 10, 9, 8.5, 8, 7.7, 7.5])
    k, found = KSelector.kneedle(ks, inertia)
    assert found and k == 3


def test_no_elbow_on_straight_line():
    ks = np.arange(2, 8)
    _, found = KSelector.kneedle(ks, 10.0 - ks)
    assert not found


def test_labels_and_predict_consistent():
    X = _blobs(2)
    km = KMeansCustom(4, random_state=0).fit(X)
    np.testing.assert_array_equal(km.predict(X), km.labels_)
    assert km.cluster_centers_.shape == (4, 2)


def _synthetic_sweep(silhouette, ch, db, k_min=2):
    ks = np.arange(k_min, k_min + len(silhouette))
    inertia = np.array([100, 40, 15, 12, 10, 9, 8.5, 8, 7.7])[:len(ks)]   # codo en el 3.er K
    return {"k": ks, "inertia": inertia, "silhouette": np.asarray(silhouette, float),
            "ch": np.asarray(ch, float), "db": np.asarray(db, float)}


def test_monotone_silhouette_is_excluded_from_vote():
    sil = np.linspace(0.30, 0.40, 9)                     # monótona creciente: óptimo en K=10
    ch = [50, 70, 90, 80, 70, 60, 50, 40, 30]            # máx. en K=4
    db = [1.2, 1.0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]   # mín. en K=4
    best, elbow_k, found, rule = KSelector(2, 10, "vote").select(_synthetic_sweep(sil, ch, db))
    assert found and elbow_k == 4 and best == 4
    assert "Excluidos: silueta máx. (K=10, borde superior del rango)." in rule
    assert "Votaron: codo (Kneedle)=4, Calinski-Harabasz máx.=4, Davies-Bouldin mín.=4." in rule
    assert "Aviso: La silueta mejora hasta K=10 (borde del rango); se excluye de la votación" in rule


def test_ch_optimum_at_k2_votes_when_k_min_is_2():
    sil = [0.50, 0.45, 0.48, 0.40, 0.35, 0.33, 0.31, 0.30, 0.29]   # máx. en K=2
    ch = [120, 100, 90, 80, 70, 60, 50, 40, 30]                    # máx. en K=2
    db = [0.7, 0.9, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]             # mín. en K=2
    best, _, _, rule = KSelector(2, 10, "vote").select(_synthetic_sweep(sil, ch, db))
    assert best == 2
    assert "Calinski-Harabasz máx.=2" in rule.splitlines()[1]
    assert "Excluidos: ninguno." in rule and "Aviso" not in rule


def test_optimum_at_k_min_3_is_excluded():
    sil = [0.50, 0.45, 0.48, 0.40, 0.35, 0.33, 0.31, 0.30]         # máx. en K=3 (borde)
    ch = [120, 100, 130, 80, 70, 60, 50, 40]                       # máx. en K=5
    db = [0.7, 0.9, 0.6, 1.0, 1.1, 1.2, 1.3, 1.4]                  # mín. en K=5
    best, _, _, rule = KSelector(3, 10, "vote").select(_synthetic_sweep(sil, ch, db, k_min=3))
    assert best == 5
    assert "silueta máx. (K=3, borde inferior del rango)" in rule
    assert "Considere reducir --k-min." in rule


def test_tie_resolved_by_mean_silhouette():
    sil = [0.30, 0.31, 0.32, 0.45, 0.34, 0.33, 0.32, 0.31, 0.30]   # máx. en K=5
    ch = [50, 90, 60, 55, 50, 45, 40, 35, 30]                      # máx. en K=3
    db = [1.2, 1.1, 1.0, 1.1, 1.2, 1.3, 1.4, 0.5, 1.5]             # mín. en K=9
    best, elbow_k, _, rule = KSelector(2, 10, "vote").select(_synthetic_sweep(sil, ch, db))
    assert elbow_k == 4   # cuatro votos distintos: 4, 5, 3, 9
    assert best == 5
    assert "Empate a 1 voto(s) entre K=3 (silueta 0.310), K=4 (silueta 0.320), "            "K=5 (silueta 0.450), K=9 (silueta 0.310); gana K=5 por mayor silueta promedio." in rule


def test_all_criteria_at_edge_falls_back_to_elbow():
    sil = np.linspace(0.30, 0.40, 9)
    ch = np.linspace(50, 90, 9)
    db = np.linspace(1.5, 0.5, 9)
    best, elbow_k, _, rule = KSelector(2, 10, "vote").select(_synthetic_sweep(sil, ch, db))
    assert best == elbow_k == 4
    assert "Ningún criterio de calidad tiene un óptimo válido" in rule
