"""SCÈNE 2 — Recherche exacte contre index HNSW, dans les deux bases, côte à côte.

    docker compose exec app python scripts/scene2.py                 # sur les films
    docker compose exec app python scripts/scene2.py --film "Titanic"
    docker compose exec app python scripts/scene2.py --table bench   # sur le million de vecteurs
                                                                     # (après benchmark.py)
Ajoutez --auto pour enchaîner sans pause.
"""
import argparse
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cine.bases import ClickHouse, Postgres, en_numpy  # noqa: E402
from ui import FIN, GRAS, GRIS, OR, ROSE, ROUGE, VERT, code, couper, pause, titre  # noqa: E402

REPETITIONS = 5


def mesurer(base, q, table, colonnes, **kw):
    base.chercher(q, k=10, table=table, colonnes=colonnes, **kw)  # échauffement
    temps, lignes = [], None
    for _ in range(REPETITIONS):
        lignes, ms = base.chercher(q, k=10, table=table, colonnes=colonnes, **kw)
        temps.append(ms)
    return lignes, statistics.median(temps)


def deux_colonnes(gauche: list[str], droite: list[str], largeur: int = 44):
    import re
    nu = lambda s: re.sub(r"\033\[[0-9;]*m", "", s)  # noqa: E731
    for i in range(max(len(gauche), len(droite))):
        g = gauche[i] if i < len(gauche) else ""
        d = droite[i] if i < len(droite) else ""
        print(f"  {g}{' ' * max(1, largeur - len(nu(g)))}{d}")


def bloc(base, lignes, ms, index_utilise, couleur, avec_titres):
    out = [f"{couleur}{GRAS}{base.nom}{FIN}",
           f"temps médian : {GRAS}{ms:8.2f} ms{FIN}",
           f"index utilisé : {VERT + 'OUI' if index_utilise else ROUGE + 'NON'}{FIN}"]
    for r in lignes[:5]:
        nom = couper(r[1], 28) if avec_titres else f"vecteur n°{r[0]}"
        out.append(f"{GRIS}{1 - r[-1]:.3f}{FIN}  {nom}")
    return out


def rappel(reference, lignes):
    ref = {r[0] for r in reference[:10]}
    return len(ref & {r[0] for r in lignes[:10]}) / max(1, len(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="Inception")
    ap.add_argument("--table", default="films", choices=["films", "bench"])
    ap.add_argument("--annee", type=int, default=1990, help="filtre de l'étape 4 : films sortis avant cette année")
    ap.add_argument("--auto", action="store_true")
    args = ap.parse_args()

    pg, ch = Postgres(), ClickHouse()
    avec_titres = args.table == "films"
    colonnes = "id, titre" if avec_titres else "id"

    if avec_titres:
        r = pg.conn.execute(
            "SELECT id, titre, annee, embedding FROM films WHERE titre ILIKE %s ORDER BY popularite DESC LIMIT 1",
            (f"%{args.film}%",)).fetchone()
        if not r:
            sys.exit(f"Aucun film ne contient « {args.film} » dans son titre.")
        q = en_numpy(r[3])
        nom = f"{r[1]} ({r[2]})"
    else:
        r = pg.conn.execute("SELECT id, embedding FROM bench ORDER BY id LIMIT 1").fetchone()
        q = en_numpy(r[1])
        nom = f"vecteur n°{r[0]}"
    n = pg.nb_lignes(args.table)

    titre(f"SCÈNE 2 · Les 10 plus proches voisins de « {nom} » parmi {n:,} vecteurs".replace(",", " "))
    print(f"  {GRIS}{pg.version()}  |  {ch.version()}{FIN}")
    pause()

    # ---------------------------------------------------------------- 1 --
    titre("1. Recherche EXACTE : on compare à tout le monde")
    print(f"  {GRIS}pgvector :{FIN}");   code("SET LOCAL enable_indexscan = off;\n" + pg.sql_recherche(args.table, colonnes, 10).replace("%(q)s", ":q"))
    print(f"  {GRIS}ClickHouse :{FIN}"); code(ch.sql_recherche(args.table, colonnes, 10) + "\nSETTINGS use_skip_indexes = 0")
    pause("Entrée pour lancer…")
    ex_pg, ms_ex_pg = mesurer(pg, q, args.table, colonnes, exact=True)
    ex_ch, ms_ex_ch = mesurer(ch, q, args.table, colonnes, exact=True)
    deux_colonnes(bloc(pg, ex_pg, ms_ex_pg, pg.utilise_index(q, args.table, exact=True), VERT, avec_titres),
                  bloc(ch, ex_ch, ms_ex_ch, ch.utilise_index(q, args.table, exact=True), ROSE, avec_titres))
    pause()

    # ---------------------------------------------------------------- 2 --
    titre("2. Avec l'index HNSW : on se promène dans le graphe")
    code(pg.sql_recherche(args.table, colonnes, 10).replace("%(q)s", ":q") + "   -- pgvector, index utilisé tout seul")
    pause("Entrée pour lancer…")
    ix_pg, ms_ix_pg = mesurer(pg, q, args.table, colonnes)
    ix_ch, ms_ix_ch = mesurer(ch, q, args.table, colonnes)
    deux_colonnes(bloc(pg, ix_pg, ms_ix_pg, pg.utilise_index(q, args.table), VERT, avec_titres),
                  bloc(ch, ix_ch, ms_ix_ch, ch.utilise_index(q, args.table), ROSE, avec_titres))
    print()
    deux_colonnes([f"→ {ms_ex_pg / max(ms_ix_pg, 1e-3):.0f}× plus rapide · recall@10 = {rappel(ex_pg, ix_pg):.1f}"],
                  [f"→ {ms_ex_ch / max(ms_ix_ch, 1e-3):.0f}× plus rapide · recall@10 = {rappel(ex_ch, ix_ch):.1f}"])
    if n < 1000:
        print(f"\n  {GRIS}(Avec si peu de lignes, Postgres préfère parfois lire toute la table : c'est normal.){FIN}")
    pause()

    # ---------------------------------------------------------------- 3 --
    titre("3. Le curseur vitesse ↔ précision (taille de la liste de candidats)")
    print(f"  {GRIS}pgvector : SET hnsw.ef_search = N   |   ClickHouse : SETTINGS hnsw_candidate_list_size_for_search = N{FIN}\n")
    print(f"  {'N':>5}   {VERT}{'pgvector ms':>12} {'recall':>7}{FIN}   {ROSE}{'ClickHouse ms':>14} {'recall':>7}{FIN}")
    for ef in (10, 40, 100, 400):
        a, ma = mesurer(pg, q, args.table, colonnes, ef=ef)
        b, mb = mesurer(ch, q, args.table, colonnes, ef=ef)
        print(f"  {ef:>5}   {ma:12.2f} {rappel(ex_pg, a):7.1f}   {mb:14.2f} {rappel(ex_ch, b):7.1f}")
    print(f"\n  {OR}Plus N est grand, plus on explore de candidats : meilleur recall, requête plus lente.{FIN}")

    # ---------------------------------------------------------------- 4 --
    if avec_titres:
        pause()
        filtre = f"annee < {args.annee}"
        titre(f"4. Le piège du filtre : « comme {nom} » ET {filtre}")
        code(pg.sql_recherche("films", colonnes, 10, filtre).replace("%(q)s", ":q"))
        pause("Entrée pour lancer…")
        a, ma = pg.chercher(q, k=10, colonnes=colonnes, filtre=filtre)
        b, mb = pg.chercher(q, k=10, colonnes=colonnes, filtre=filtre, iteratif=True)
        c, mc = ch.chercher(q, k=10, colonnes=colonnes, filtre=filtre)
        d, md = ch.chercher(q, k=10, colonnes=colonnes, filtre=filtre, iteratif=True)
        lignes = [
            (VERT, "pgvector, index seul", a, ma, "l'index donne ef_search candidats, puis le filtre en retire"),
            (VERT, "pgvector, parcours itératif", b, mb, "SET hnsw.iterative_scan = relaxed_order (pgvector 0.8)"),
            (ROSE, "ClickHouse, réglage par défaut", c, mc, "post-filtrage : même problème"),
            (ROSE, "ClickHouse, ×50 candidats", d, md, "SETTINGS vector_search_postfilter_multiplier = 50"),
        ]
        for coul, etiquette, res, ms, note in lignes:
            print(f"  {coul}{etiquette:30}{FIN} {GRAS}{len(res):2}/10 résultats{FIN} ({ms:5.1f} ms)  {GRIS}{note}{FIN}")
        for r in b[:5]:
            print(f"     {GRIS}{1 - r[-1]:.3f}{FIN}  {r[1]}")
    print(f"\n{GRAS}Fin de la scène 2.{FIN}")


if __name__ == "__main__":
    main()
