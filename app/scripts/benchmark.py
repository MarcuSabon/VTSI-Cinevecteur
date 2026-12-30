"""Le match pgvector vs ClickHouse : temps, recall@10, construction et taille de l'index.

    docker compose exec app python scripts/benchmark.py                  # films + 1 000 000 vecteurs (~30-60 min)
    docker compose exec app python scripts/benchmark.py --taille 200000  # version rapide (~5-10 min)
    docker compose exec app python scripts/benchmark.py --sans-synthetique  # films seulement (~1 min)

Protocole (identique pour les deux bases) :
  * mêmes vecteurs, normalisés, distance cosinus ;
  * même index HNSW : M=16, ef_construction=64, vecteurs en float32 ;
  * réglage de recherche par défaut de chaque base pour le tableau principal,
    puis un balayage de la taille de la liste de candidats (ef_search) pour le graphique ;
  * temps mesuré côté client (aller-retour complet), médiane sur toutes les requêtes ;
  * recall@10 calculé par rapport aux 10 vrais voisins (calcul exact avec numpy).
Le jeu « synthétique » imite des embeddings : 1 000 groupes de vecteurs aléatoires
(on n'a pas un million de films). Résultats : data/resultats_benchmark.json
et presentation/donnees/resultats.js (lu automatiquement par la présentation).
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cine import config  # noqa: E402
from cine.bases import ClickHouse, Postgres, en_numpy  # noqa: E402
from ui import FIN, GRAS, GRIS, OR, ROSE, VERT, titre  # noqa: E402

BALAYAGE = [10, 20, 40, 80, 160, 320]


def info_machine():
    ram = 0
    try:
        with open("/proc/meminfo") as f:
            ram = int(f.readline().split()[1]) / 1e6
    except Exception:
        pass
    return {"processeurs": os.cpu_count(), "ram_go": round(ram, 1), "systeme": platform.system()}


def top10_numpy(Q, X, ids):
    s = Q @ X.T
    idx = np.argpartition(-s, 10, axis=1)[:, :10]
    return [set(ids[i] for i in ligne) for ligne in idx]


def mesurer(base, requetes, table, verite, **kw):
    """Renvoie (temps médian ms, recall@10 moyen)."""
    for q in requetes[:3]:
        base.chercher(q, k=10, table=table, colonnes="id", **kw)  # échauffement
    temps, rappels, serveur = [], [], []
    for q, vrai in zip(requetes, verite):
        lignes, ms = base.chercher(q, k=10, table=table, colonnes="id", **kw)
        temps.append(ms)
        serveur.append(getattr(base, "dernier_ms_serveur", 0.0))
        rappels.append(len(vrai & {int(r[0]) for r in lignes}) / 10)
    mesurer.serveur = statistics.median(serveur)
    return statistics.median(temps), float(np.mean(rappels))


def match(pg, ch, table, requetes, verite, n_exact):
    res = {}
    for base, cle, coul in ((pg, "pg", VERT), (ch, "ch", ROSE)):
        print(f"  {coul}{base.nom}{FIN}")
        t_index = base.creer_index(table)
        taille = base.taille_index_mo(table)
        print(f"    index HNSW construit en {t_index:.1f} s ({taille:.0f} Mo)")
        ms_ex, r_ex = mesurer(base, requetes[:n_exact], table, verite[:n_exact], exact=True)
        print(f"    exact : {ms_ex:9.2f} ms   (recall {r_ex:.3f}, {n_exact} requêtes)")
        utilise = base.utilise_index(requetes[0], table)
        ms_ix, r_ix = mesurer(base, requetes, table, verite)
        print(f"    index : {ms_ix:9.2f} ms   (recall@10 {r_ix:.3f}, {len(requetes)} requêtes)"
              f"{'' if utilise else '  ⚠ le planificateur n’a PAS utilisé l’index'}")
        res[cle] = {"exact_ms": round(ms_ex, 2), "index_ms": round(ms_ix, 2), "recall": round(r_ix, 3),
                    "index_ms_serveur": round(mesurer.serveur, 2) if cle == "ch" else None,
                    "index_s": round(t_index, 1), "index_mo": round(taille, 1),
                    "index_utilise": utilise}
    return res


def balayage(pg, ch, table, requetes, verite):
    out = {"pg": [], "ch": []}
    print(f"\n  {'N':>5}   {VERT}{'pgvector ms':>12} {'recall':>7}{FIN}   {ROSE}{'ClickHouse ms':>14} {'recall':>7}{FIN}")
    for ef in BALAYAGE:
        a = mesurer(pg, requetes, table, verite, ef=ef)
        b = mesurer(ch, requetes, table, verite, ef=ef)
        out["pg"].append({"ef": ef, "ms": round(a[0], 2), "recall": round(a[1], 3)})
        out["ch"].append({"ef": ef, "ms": round(b[0], 2), "recall": round(b[1], 3)})
        print(f"  {ef:>5}   {a[0]:12.2f} {a[1]:7.3f}   {b[0]:14.2f} {b[1]:7.3f}")
    return out


def synthetique(n, dim, nb_requetes, graine=0):
    """Générateur par paquets : 1 000 « thèmes » + bruit, normalisés (comme des embeddings)."""
    rng = np.random.default_rng(graine)
    centres = rng.normal(size=(1000, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    bruit = 0.7 / np.sqrt(dim)

    def tirer(k):
        v = centres[rng.integers(0, len(centres), k)] + rng.normal(scale=bruit, size=(k, dim)).astype(np.float32)
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)

    requetes = tirer(nb_requetes)

    def paquets(taille=50_000):
        for debut in range(0, n, taille):
            k = min(taille, n - debut)
            yield debut, tirer(k)

    return requetes, paquets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taille", type=int, default=1_000_000, help="nombre de vecteurs synthétiques")
    ap.add_argument("--requetes", type=int, default=100)
    ap.add_argument("--requetes-exactes", type=int, default=20,
                    help="la recherche exacte sur 1 M est lente : on la mesure sur moins de requêtes")
    ap.add_argument("--sans-films", action="store_true")
    ap.add_argument("--sans-synthetique", action="store_true")
    args = ap.parse_args()

    pg, ch = Postgres(), ClickHouse()
    try:  # le réglage n'existe qu'une fois la bibliothèque pgvector chargée
        pg.conn.execute("LOAD 'vector'")
        ef_pg = int(pg.conn.execute("SHOW hnsw.ef_search").fetchone()[0])
    except Exception:
        ef_pg = 40
    ef_ch = int(ch.client.command("SELECT value FROM system.settings WHERE name = 'hnsw_candidate_list_size_for_search'"))
    resultats = {
        "date": time.strftime("%Y-%m-%d %H:%M"), "machine": info_machine(),
        "versions": {"pg": pg.version(), "ch": ch.version()},
        "reglages": {"m": config.HNSW_M, "ef_construction": config.HNSW_EF_CONSTRUCTION,
                     "ef_search_pg": ef_pg, "ef_search_ch": ef_ch},
    }
    t_total = time.perf_counter()

    # ------------------------------------------------------------- films --
    if not args.sans_films:
        lignes = pg.conn.execute("SELECT id, embedding FROM films ORDER BY id").fetchall()
        ids = np.array([r[0] for r in lignes])
        X = np.stack([en_numpy(r[1]) for r in lignes])
        rng = np.random.default_rng(0)
        choix = rng.choice(len(X), size=min(args.requetes, len(X)), replace=False)
        Q = X[choix]
        verite = top10_numpy(Q, X, ids)
        titre(f"Films : {len(X):,} vecteurs de {X.shape[1]} dimensions".replace(",", " "))
        resultats["films"] = {"n": len(X), "requetes": len(Q),
                              **match(pg, ch, "films", list(Q), verite, len(Q))}
        resultats["balayage"] = {"n": len(X), "jeu": "films", **balayage(pg, ch, "films", list(Q), verite)}

    # ------------------------------------------------------- synthétique --
    if not args.sans_synthetique:
        try:  # même dimension que le modèle des films
            dim = int(pg.conn.execute("SELECT vector_dims(embedding) FROM films LIMIT 1").fetchone()[0])
        except Exception:
            dim = 384
        n = args.taille
        titre(f"Jeu synthétique : {n:,} vecteurs de {dim} dimensions".replace(",", " "))
        Q, paquets = synthetique(n, dim, args.requetes)
        pg.creer_table_bench(dim)
        ch.creer_table_bench(dim)
        meilleurs_s = np.full((len(Q), 10), -2.0, dtype=np.float32)
        meilleurs_i = np.zeros((len(Q), 10), dtype=np.int64)
        t0 = time.perf_counter()
        for debut, X in paquets():
            ids = np.arange(debut, debut + len(X))
            pg.copier("bench", ["id", "embedding"], ["int4", "vector"], ((int(i), v) for i, v in zip(ids, X)))
            ch.inserer("bench", ["id", "embedding"], [ids.tolist(), X.tolist()])
            s = Q @ X.T  # vérité terrain, calculée au fil de l'eau
            tout_s = np.concatenate([meilleurs_s, s], axis=1)
            tout_i = np.concatenate([meilleurs_i, np.broadcast_to(ids, s.shape)], axis=1)
            garde = np.argpartition(-tout_s, 10, axis=1)[:, :10]
            meilleurs_s = np.take_along_axis(tout_s, garde, 1)
            meilleurs_i = np.take_along_axis(tout_i, garde, 1)
            fait = debut + len(X)
            print(f"\r  insertion {fait:,}/{n:,} ({time.perf_counter() - t0:.0f} s)".replace(",", " "), end="", flush=True)
        print()
        pg.conn.execute("VACUUM ANALYZE bench")
        print(f"  {GRIS}fusion des morceaux ClickHouse (OPTIMIZE FINAL)…{FIN}")
        ch.optimiser("bench")
        verite = [set(int(i) for i in ligne) for ligne in meilleurs_i]
        resultats["synthetique"] = {"n": n, "requetes": len(Q), "requetes_exactes": min(args.requetes_exactes, len(Q)),
                                    **match(pg, ch, "bench", list(Q), verite, min(args.requetes_exactes, len(Q)))}
        resultats["balayage"] = {"n": n, "jeu": "synthetique", **balayage(pg, ch, "bench", list(Q), verite)}

    # ----------------------------------------------------------- sortie --
    resultats["duree_s"] = round(time.perf_counter() - t_total)
    with open(os.path.join(config.DATA_DIR, "resultats_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(resultats, f, indent=2, ensure_ascii=False)
    dossier = os.path.join(config.PRESENTATION_DIR, "donnees")
    os.makedirs(dossier, exist_ok=True)
    with open(os.path.join(dossier, "resultats.js"), "w", encoding="utf-8") as f:
        f.write("// Généré automatiquement par scripts/benchmark.py — ne pas modifier à la main\n")
        f.write(f"window.CINE_RESULTATS = {json.dumps(resultats, ensure_ascii=False)};\n")
    print(f"\n{GRAS}{OR}Terminé en {resultats['duree_s'] // 60} min {resultats['duree_s'] % 60} s.{FIN} "
          f"Résultats : data/resultats_benchmark.json + presentation/donnees/resultats.js")


if __name__ == "__main__":
    main()
