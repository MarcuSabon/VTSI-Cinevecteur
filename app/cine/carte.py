"""Carte des films : projection 2D des vecteurs (UMAP) et placement des requêtes."""
from __future__ import annotations

import numpy as np


def projeter(vecteurs: np.ndarray, graine: int = 42) -> np.ndarray:
    """Écrase les vecteurs (384 dimensions) en 2D, en gardant les voisins proches ensemble.

    Renvoie des coordonnées normalisées dans [0, 1].
    """
    n = len(vecteurs)
    if n < 20:  # trop peu de points pour UMAP
        from numpy.linalg import svd
        c = vecteurs - vecteurs.mean(0)
        xy = c @ svd(c, full_matrices=False)[2][:2].T
    else:
        import umap

        xy = umap.UMAP(
            n_neighbors=min(15, n - 1), min_dist=0.08, metric="cosine",
            random_state=graine, n_jobs=1,
        ).fit_transform(vecteurs)
    xy = xy - xy.min(0)
    xy = xy / np.maximum(xy.max(0), 1e-9)
    return (0.03 + 0.94 * xy).astype(np.float32)


def placer_requete(voisins_xy: list[tuple[float, float]], distances: list[float]) -> tuple[float, float]:
    """Position approchée d'une requête sur la carte : moyenne de ses voisins,
    pondérée par leur proximité (on ne recalcule pas UMAP en direct)."""
    if not voisins_xy:
        return 0.5, 0.5
    p = np.array([max(1e-3, 1.0 - d) ** 4 for d in distances])
    xy = np.array(voisins_xy, dtype=float)
    x, y = (xy * p[:, None]).sum(0) / p.sum()
    return float(x), float(y)
