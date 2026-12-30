"""Transformation d'un texte en vecteur (embedding)."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np

from . import config


class EncodeurST:
    """Modèle sentence-transformers. Les vecteurs sont normalisés (longueur 1)."""

    def __init__(self, nom: str):
        from sentence_transformers import SentenceTransformer

        self.nom = nom
        self.modele = SentenceTransformer(nom, device="cpu")
        # Par défaut le modèle coupe les textes après 128 tokens ; résumé + réalisateur + acteurs
        # + mots-clés dépassent souvent. 256 reste dans ce que le modèle sait lire (512 max).
        self.modele.max_seq_length = 256
        self.dim = int(self.modele.get_sentence_embedding_dimension())

    def encode(self, textes: list[str], progression: bool = False) -> np.ndarray:
        v = self.modele.encode(
            textes,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=progression,
        )
        return v.astype(np.float32)


class EncodeurFactice:
    """Encodeur de TEST uniquement (aucun réseau de neurones).

    Il « hache » les mots et morceaux de mots dans 384 cases. Deux textes qui
    partagent des mots seront proches, mais il ne comprend pas les synonymes.
    Sert à vérifier la chaîne technique quand le vrai modèle n'est pas disponible.
    """

    def __init__(self, dim: int = 384):
        self.nom = "factice"
        self.dim = dim

    def _jetons(self, texte: str):
        mots = re.findall(r"\w+", texte.lower())
        for m in mots:
            yield m
            for i in range(max(1, len(m) - 3)):
                yield m[i : i + 4]

    def encode(self, textes: list[str], progression: bool = False) -> np.ndarray:
        out = np.zeros((len(textes), self.dim), dtype=np.float32)
        for i, t in enumerate(textes):
            for j in self._jetons(t):
                h = int.from_bytes(hashlib.md5(j.encode()).digest()[:8], "little")
                out[i, h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0
        out += 1e-6
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out


@lru_cache(maxsize=1)
def encodeur():
    if config.ENCODEUR == "factice":
        return EncodeurFactice()
    return EncodeurST(config.MODELE)
