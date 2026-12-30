"""Prépare toute la démo en une commande.

  1. lit le catalogue (data/films.jsonl si vous avez lancé telecharger_tmdb.py,
     sinon le petit catalogue de secours data/films_secours.jsonl) ;
  2. calcule l'embedding de chaque film (titre + résumé) ;
  3. calcule la carte 2D (UMAP) ;
  4. charge les films dans PostgreSQL + pgvector ET dans ClickHouse, avec un index HNSW ;
  5. écrit les données utilisées par la présentation (presentation/donnees/*.js).

Usage :  python scripts/charger.py
"""
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cine import config  # noqa: E402
from cine.bases import ClickHouse, Postgres  # noqa: E402
from cine.carte import placer_requete, projeter  # noqa: E402
from cine.films import FAMILLES, NOMS_FAMILLES, charger_catalogue, langue_catalogue, texte_a_encoder  # noqa: E402
from cine.modele import encodeur  # noqa: E402


def etape(n, texte):
    print(f"\n\033[1;33m[{n}/6]\033[0m {texte}", flush=True)


def ecrire_js(nom: str, variable: str, donnees) -> None:
    dossier = os.path.join(config.PRESENTATION_DIR, "donnees")
    os.makedirs(dossier, exist_ok=True)
    with open(os.path.join(dossier, nom), "w", encoding="utf-8") as f:
        f.write(f"// Généré automatiquement par scripts/{os.path.basename(sys.argv[0])} — ne pas modifier à la main\n")
        f.write(f"window.{variable} = {json.dumps(donnees, ensure_ascii=False)};\n")
    print(f"  → presentation/donnees/{nom}")


def main():
    t_debut = time.perf_counter()

    etape(1, "Lecture du catalogue")
    films, est_tmdb = charger_catalogue()
    print(f"  {len(films)} films · source : {'data/films.jsonl (TMDB ou CSV importé)' if est_tmdb else 'catalogue de secours (lancez telecharger_tmdb.py ou importer_csv.py)'}")

    etape(2, f"Calcul des embeddings (modèle : {config.MODELE if config.ENCODEUR != 'factice' else 'FACTICE, test uniquement'})")
    enc = encodeur()
    t0 = time.perf_counter()
    vecteurs = enc.encode([texte_a_encoder(f) for f in films], progression=True)
    print(f"  {vecteurs.shape[0]} vecteurs de {vecteurs.shape[1]} dimensions en {time.perf_counter() - t0:.1f} s")

    etape(3, "Carte 2D (UMAP)")
    t0 = time.perf_counter()
    xy = projeter(vecteurs)
    print(f"  terminé en {time.perf_counter() - t0:.1f} s")

    pg, ch = Postgres(), ClickHouse()
    dim = enc.dim

    etape(4, f"Chargement dans {pg.version()}")
    pg.creer_table_films(dim)
    t0 = time.perf_counter()
    pg.copier(
        "films",
        ["id", "titre", "titre_original", "annee", "genres", "famille", "resume", "affiche", "popularite", "x", "y", "embedding"],
        ["int4", "text", "text", "int4", "text[]", "text", "text", "text", "float4", "float4", "float4", "vector"],
        ((f["id"], f["titre"], f.get("titre_original", ""), f.get("annee", 0), f.get("genres", []), f["famille"],
          f["resume"], f.get("affiche", ""), f.get("popularite", 0.0), float(xy[i, 0]), float(xy[i, 1]), vecteurs[i])
         for i, f in enumerate(films)),
    )
    pg_insert = time.perf_counter() - t0
    pg_index = pg.creer_index("films")
    print(f"  insertion {pg_insert:.1f} s · index HNSW {pg_index:.1f} s ({pg.taille_index_mo('films'):.1f} Mo)")

    etape(5, f"Chargement dans {ch.version()}")
    ch.creer_table_films(dim)
    t0 = time.perf_counter()
    for debut in range(0, len(films), 5000):
        lot = films[debut:debut + 5000]
        ch.inserer(
            "films",
            ["id", "titre", "titre_original", "annee", "genres", "famille", "resume", "affiche", "popularite", "x", "y", "embedding"],
            [[f["id"] for f in lot], [f["titre"] for f in lot], [f.get("titre_original", "") for f in lot],
             [max(0, int(f.get("annee", 0))) for f in lot], [f.get("genres", []) for f in lot],
             [f["famille"] for f in lot], [f["resume"] for f in lot], [f.get("affiche", "") for f in lot],
             [float(f.get("popularite", 0)) for f in lot],
             [float(v) for v in xy[debut:debut + len(lot), 0]], [float(v) for v in xy[debut:debut + len(lot), 1]],
             vecteurs[debut:debut + len(lot)].tolist()],
        )
    ch.optimiser("films")
    ch_insert = time.perf_counter() - t0
    ch_index = ch.creer_index("films")
    print(f"  insertion {ch_insert:.1f} s · index HNSW {ch_index:.1f} s ({ch.taille_index_mo('films'):.1f} Mo)")

    etape(6, "Données pour la présentation")
    # --- Bande-annonce : la recherche par mots-clés vs la recherche vectorielle
    req = config.REQUETE_BANDE_ANNONCE
    # Recherche par mots-clés, dans la langue des résumés (sinon la comparaison serait injuste)
    langue = langue_catalogue(films)
    if langue == "en":
        sql_like = "SELECT titre FROM films WHERE resume LIKE '%dream%' AND resume LIKE '%steal%'"
    else:
        sql_like = "SELECT titre FROM films WHERE resume LIKE '%rêve%' AND resume LIKE '%voler des idées%'"
    nb_like = len(pg.conn.execute(sql_like).fetchall())
    q = enc.encode([req])[0]
    res, ms = pg.chercher(q, k=10)
    index_par_id = {f["id"]: i for i, f in enumerate(films)}
    voisins = [index_par_id[r[0]] for r in res]
    qx, qy = placer_requete([tuple(xy[i]) for i in voisins], [r[4] for r in res])
    ecrire_js("bande_annonce.js", "CINE_BANDE_ANNONCE", {
        "requete": req, "like_sql": sql_like, "like_lignes": nb_like,
        "resultats": [{"titre": r[1], "annee": r[2], "similarite": round(1 - r[4], 3)} for r in res[:5]],
        "ms": round(ms, 1), "nb_films": len(films), "source": "TMDB" if est_tmdb else "secours", "langue": langue,
    })

    # --- Carte : un échantillon de points + quelques titres connus, sans chevauchement
    rng = random.Random(1)
    tous = list(range(len(films)))
    echantillon = set(tous if len(tous) <= 4000 else rng.sample(tous, 4000))
    etiquettes, places = [], []
    for i in voisins[:3]:
        etiquettes.append(i)
        places.append(xy[i])
    for i in sorted(tous, key=lambda i: -films[i].get("popularite", 0)):
        if len(etiquettes) >= 26:
            break
        if all(np.hypot(*(xy[i] - p)) > 0.075 for p in places):
            etiquettes.append(i)
            places.append(xy[i])
    echantillon |= set(etiquettes)
    lab = set(etiquettes)
    fam_idx = {n: k for k, n in enumerate(NOMS_FAMILLES)}
    points = [[round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4), fam_idx[films[i]["famille"]],
               films[i]["titre"] if i in lab else None] for i in sorted(echantillon)]
    ecrire_js("carte.js", "CINE_CARTE", {
        "familles": [{"nom": n, "couleur": c} for n, c, _ in FAMILLES],
        "points": points, "nb_films": len(films),
        "requete": {"texte": req, "x": round(qx, 4), "y": round(qy, 4),
                    "voisins": [[round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4), films[i]["titre"]] for i in voisins[:3]]},
    })

    with open(os.path.join(config.DATA_DIR, "chargement.json"), "w", encoding="utf-8") as f:
        json.dump({"nb_films": len(films), "source": "TMDB" if est_tmdb else "secours", "modele": enc.nom,
                   "dim": dim, "pg": {"insertion_s": pg_insert, "index_s": pg_index},
                   "ch": {"insertion_s": ch_insert, "index_s": ch_index}}, f, indent=2)

    print(f"\n\033[1;32mTerminé en {time.perf_counter() - t_debut:.0f} s.\033[0m "
          f"Bande-annonce : LIKE → {nb_like} ligne(s) ; recherche vectorielle → {res[0][1]}, {res[1][1]}, {res[2][1]}")


if __name__ == "__main__":
    main()
