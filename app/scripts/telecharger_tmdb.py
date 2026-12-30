"""Télécharge ~10 000 films populaires avec leur résumé en français depuis l'API TMDB.

Usage (dans le conteneur) :
    python scripts/telecharger_tmdb.py            # 500 pages x 20 films
    python scripts/telecharger_tmdb.py --pages 50 # test rapide (1 000 films)

Il faut un « jeton d'accès en lecture » (API Read Access Token) TMDB, gratuit :
themoviedb.org > Paramètres > API. Le mettre dans le fichier .env : TMDB_TOKEN=...
(une ancienne « clé API » v3 de 32 caractères fonctionne aussi).

Ce produit utilise l'API TMDB mais n'est ni approuvé ni certifié par TMDB.
"""
import argparse
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cine import config  # noqa: E402
from cine.films import GENRES_TMDB  # noqa: E402

URL = "https://api.themoviedb.org/3/discover/movie"


def session_tmdb() -> tuple[requests.Session, dict]:
    jeton = config.TMDB_TOKEN.strip()
    if not jeton:
        sys.exit("TMDB_TOKEN est vide : ajoutez votre jeton TMDB dans le fichier .env (voir README).")
    s = requests.Session()
    s.headers["Accept"] = "application/json"
    params = {}
    if jeton.startswith("eyJ"):  # jeton d'accès v4 (JWT)
        s.headers["Authorization"] = f"Bearer {jeton}"
    else:  # ancienne clé API v3
        params["api_key"] = jeton
    return s, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=500, help="20 films par page, 500 pages max")
    ap.add_argument("--sortie", default=os.path.join(config.DATA_DIR, "films.jsonl"))
    args = ap.parse_args()

    s, base = session_tmdb()
    vus, films, sans_resume = set(), [], 0
    for page in range(1, min(args.pages, 500) + 1):
        params = dict(base, language="fr-FR", sort_by="vote_count.desc", include_adult="false",
                      include_video="false", page=page)
        for essai in range(5):
            r = s.get(URL, params=params, timeout=30)
            if r.status_code == 429:  # trop de requêtes : on attend
                time.sleep(2 + essai * 2)
                continue
            break
        if r.status_code == 401:
            sys.exit("TMDB refuse le jeton (401). Vérifiez TMDB_TOKEN dans .env.")
        r.raise_for_status()
        for m in r.json().get("results", []):
            if m["id"] in vus:
                continue
            vus.add(m["id"])
            resume = (m.get("overview") or "").strip()
            if len(resume) < 40:  # pas de résumé en français : inutilisable
                sans_resume += 1
                continue
            date = m.get("release_date") or ""
            films.append({
                "id": m["id"],
                "titre": m.get("title") or m.get("original_title"),
                "titre_original": m.get("original_title") or "",
                "annee": int(date[:4]) if date[:4].isdigit() else 0,
                "genres": [GENRES_TMDB[g] for g in m.get("genre_ids", []) if g in GENRES_TMDB],
                "resume": resume,
                "affiche": m.get("poster_path") or "",
                "popularite": float(m.get("vote_count") or 0),
            })
        if page % 25 == 0:
            print(f"  page {page}/{args.pages} · {len(films)} films gardés")
        time.sleep(0.05)  # rester poli avec l'API

    with open(args.sortie, "w", encoding="utf-8") as f:
        for film in films:
            f.write(json.dumps(film, ensure_ascii=False) + "\n")
    print(f"{len(films)} films écrits dans {args.sortie} ({sans_resume} ignorés faute de résumé en français).")


if __name__ == "__main__":
    main()
