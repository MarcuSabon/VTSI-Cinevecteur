"""SCÈNE 1 — Le modèle d'embedding en direct.

    docker compose exec app python scripts/scene1.py

Montre qu'un texte devient 384 nombres, que des phrases de même sens donnent des
vecteurs proches, puis laisse la salle proposer ses propres phrases.
(Ajoutez --auto pour enchaîner sans pause.)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cine.modele import encodeur  # noqa: E402
from ui import FIN, GRAS, GRIS, OR, VERT, barre, couleur_sim, couper, pause, titre  # noqa: E402

PHRASES = [
    "Un chat dort sur le canapé",
    "Un félin fait la sieste",
    "Le cours du bitcoin s'effondre",
]


def matrice(phrases, v):
    print(f"\n  {'':32}" + "".join(f"{GRIS}{i + 1:>7}{FIN}" for i in range(len(phrases))))
    for i, p in enumerate(phrases):
        ligne = "".join(f"  {couleur_sim(float(v[i] @ v[j]))}" for j in range(len(phrases)))
        print(f"  {i + 1}. {couper(p, 28):28}{ligne}")


def main():
    titre("SCÈNE 1 · Le modèle d'embedding")
    print(f"  {GRIS}from sentence_transformers import SentenceTransformer{FIN}")
    t0 = time.perf_counter()
    enc = encodeur()
    print(f"  Modèle chargé : {GRAS}{enc.nom}{FIN} ({time.perf_counter() - t0:.1f} s, sur le processeur, gratuit)")
    pause()

    titre("1. Un texte devient une liste de nombres")
    t0 = time.perf_counter()
    v = enc.encode(PHRASES)
    ms = (time.perf_counter() - t0) * 1000
    for p, x in zip(PHRASES, v):
        debut = ", ".join(f"{a:+.3f}" for a in x[:6])
        print(f"  « {p} »\n     → {OR}[{debut}, …]{FIN}  {GRIS}({len(x)} nombres){FIN}")
    print(f"\n  forme : {GRAS}{v.shape}{FIN} · calculé en {ms:.0f} ms · longueur de chaque vecteur : {np.linalg.norm(v[0]):.2f}")
    pause()

    titre("2. Similarité cosinus entre les phrases (1 = même sens)")
    matrice(PHRASES, v)
    s_chat, s_bitcoin = float(v[0] @ v[1]), float(v[0] @ v[2])
    if s_chat > s_bitcoin + 0.2:
        print(f"\n  {VERT}Chat / félin : {s_chat:.2f}{FIN}, alors qu'ils n'ont {GRAS}aucun mot en commun{FIN}.")
        print(f"  Chat / bitcoin : {s_bitcoin:.2f}, rien à voir.")
    else:
        print(f"\n  Chat / félin : {s_chat:.2f} · chat / bitcoin : {s_bitcoin:.2f} "
              f"{GRIS}(avec l'encodeur factice de test, le sens n'est pas compris){FIN}")
    pause()

    titre("3. À vous ! Proposez une phrase (Entrée vide pour finir)")
    base = None
    try:
        from cine.bases import Postgres
        base = Postgres()
    except Exception as e:  # la scène marche aussi sans la base
        print(f"  {GRIS}(base non joignable, on compare seulement aux phrases : {e.__class__.__name__}){FIN}")

    while True:
        try:
            texte = input(f"\n  {OR}▶ {FIN}").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not texte:
            break
        q = enc.encode([texte])[0]
        for p, x in zip(PHRASES, v):
            s = float(q @ x)
            print(f"    {couper(p, 32):32} {barre(max(s, 0))} {couleur_sim(s)}")
        if base:
            res, ms = base.chercher(q, k=3)
            films = " · ".join(f"{r[1]} ({1 - r[4]:.2f})" for r in res)
            print(f"    {GRIS}films les plus proches ({ms:.1f} ms) :{FIN} {films}")
    print(f"\n{GRAS}Fin de la scène 1.{FIN}")


if __name__ == "__main__":
    main()
