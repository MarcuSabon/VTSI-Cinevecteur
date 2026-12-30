"""Importe un catalogue de films depuis un fichier CSV (alternative à TMDB).

Placez le CSV dans le dossier data/ du projet, puis :
    docker compose exec app python scripts/importer_csv.py /data/mes_films.csv
    docker compose exec app python scripts/charger.py

Le script reconnaît tout seul les noms de colonnes courants (français ou anglais) :
    titre    : titre, title, original_title, name, film
    résumé   : resume, résumé, synopsis, overview, plot, description   (OBLIGATOIRE)
    année    : annee, année, year, release_year, release_date, date
    genres   : genres, genre   ("Action|Drame", "Action, Drame" ou format JSON de TMDB)
    popularité (pour garder les films les plus connus) : popularite, popularity, vote_count, votes
Sinon, précisez-les : --col-titre "Nom du film" --col-resume "Histoire".

Bonus (facultatifs, ajoutés au texte transformé en vecteur) :
    mots-clés : keywords, mots_cles          réalisateur / acteurs : fichier « credits » de TMDB 5000
Si un fichier *credits*.csv se trouve à côté (jeu Kaggle « TMDB 5000 »), il est utilisé tout seul ;
sinon : --credits /data/tmdb_5000_credits.csv  (ou --sans-credits pour l'ignorer).

Le modèle est multilingue : des résumés en anglais fonctionnent aussi, et le public
peut toujours décrire les films en français.
"""
import glob
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cine import config  # noqa: E402

COLONNES = {
    "titre": ["titre", "title", "nom_du_film", "titre_du_film", "movie_title", "film_title", "original_title",
              "name", "film", "movie", "nom"],
    "resume": ["resume", "résumé", "synopsis", "overview", "plot", "description", "summary", "histoire"],
    "annee": ["annee", "année", "year", "release_year", "release_date", "date", "date_sortie", "sortie"],
    "genres": ["genres", "genre", "categories", "catégories"],
    "popularite": ["vote_count", "votes", "num_votes", "nb_votes", "popularite", "popularité", "popularity"],
    "mots_cles": ["keywords", "mots_cles", "mots-clés", "mots_clés", "tags"],
    "id": ["id", "movie_id", "tmdb_id", "film_id"],
}

# Genres anglais -> noms utilisés par la carte des films
GENRES_EN = {
    "action": "Action", "adventure": "Aventure", "animation": "Animation", "comedy": "Comédie",
    "crime": "Crime", "documentary": "Documentaire", "drama": "Drame", "family": "Familial",
    "fantasy": "Fantastique", "history": "Histoire", "historical": "Histoire", "horror": "Horreur",
    "music": "Musique", "musical": "Musique", "mystery": "Mystère", "romance": "Romance",
    "romantic": "Romance", "science fiction": "Science-Fiction", "sci-fi": "Science-Fiction",
    "scifi": "Science-Fiction", "thriller": "Thriller", "war": "Guerre", "western": "Western",
    "tv movie": "Téléfilm", "biography": "Histoire", "sport": "Drame", "noir": "Crime",
    "science-fiction": "Science-Fiction", "comédie": "Comédie", "drame": "Drame",
    "aventure": "Aventure", "horreur": "Horreur", "fantastique": "Fantastique",
    "familial": "Familial", "guerre": "Guerre", "musique": "Musique", "mystère": "Mystère",
    "histoire": "Histoire", "documentaire": "Documentaire", "policier": "Crime",
}


def normaliser(nom: str) -> str:
    return re.sub(r"[^a-zàâçéèêëîïôûùüÿ_]", "", nom.strip().lower().replace(" ", "_"))


def trouver_colonne(entetes, cle, impose):
    if impose:
        if impose not in entetes:
            sys.exit(f"Colonne « {impose} » introuvable. Colonnes du fichier : {', '.join(entetes)}")
        return impose
    norm = {normaliser(h): h for h in entetes}
    for candidat in COLONNES[cle]:
        if normaliser(candidat) in norm:
            return norm[normaliser(candidat)]
    return None


def lire_genres(valeur: str) -> list[str]:
    valeur = (valeur or "").strip()
    if not valeur:
        return []
    if valeur.startswith("["):  # format JSON de TMDB : [{"id": 28, "name": "Action"}, …] ou ["Action", …]
        try:
            donnees = json.loads(valeur)
            noms = [d["name"] if isinstance(d, dict) else str(d) for d in donnees]
        except (json.JSONDecodeError, KeyError, TypeError):
            noms = re.findall(r"[A-Za-zÀ-ÿ][\w\s'-]+", valeur)
    else:
        noms = re.split(r"[|,;/]", valeur)
    out = []
    for n in noms:
        n = n.strip()
        if n:
            fr = GENRES_EN.get(n.lower(), n)
            if fr not in out:
                out.append(fr)
    return out


def lire_noms(valeur: str) -> list[str]:
    """Liste de noms depuis « a|b », « a, b » ou du JSON TMDB [{"name": "a"}, …]."""
    valeur = (valeur or "").strip()
    if not valeur:
        return []
    if valeur.startswith("["):
        try:
            return [d["name"] if isinstance(d, dict) else str(d) for d in json.loads(valeur)]
        except (json.JSONDecodeError, KeyError, TypeError):
            return []
    return [n.strip() for n in re.split(r"[|,;]", valeur) if n.strip()]


def lire_credits(chemin: str) -> dict:
    """Fichier credits de TMDB 5000 : movie_id -> (réalisateur, 3 acteurs principaux)."""
    out = {}
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        for ligne in csv.DictReader(f):
            try:
                cast = sorted(json.loads(ligne.get("cast") or "[]"), key=lambda c: c.get("order", 99))
                crew = json.loads(ligne.get("crew") or "[]")
            except json.JSONDecodeError:
                continue
            real = next((c["name"] for c in crew if c.get("job") == "Director"), "")
            out[str(ligne.get("movie_id") or ligne.get("id"))] = (real, [c["name"] for c in cast[:3]])
    return out


def lire_annee(valeur: str) -> int:
    m = re.search(r"(18|19|20)\d\d", valeur or "")
    return int(m.group(0)) if m else 0


def lire_nombre(valeur: str) -> float:
    try:
        return float(str(valeur).replace(",", ".").replace(" ", ""))
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser(description="Importe un CSV de films pour la démo.")
    ap.add_argument("csv", help="chemin du fichier, par ex. /data/films.csv")
    ap.add_argument("--limite", type=int, default=10000, help="garder les N films les plus populaires")
    ap.add_argument("--col-titre"); ap.add_argument("--col-resume"); ap.add_argument("--col-annee")
    ap.add_argument("--col-genres"); ap.add_argument("--col-popularite")
    ap.add_argument("--credits", help="fichier credits de TMDB 5000 (réalisateur, acteurs)")
    ap.add_argument("--sans-credits", action="store_true")
    ap.add_argument("--sortie", default=os.path.join(config.DATA_DIR, "films.jsonl"))
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        sys.exit(f"Fichier introuvable : {args.csv}\n(Mettez-le dans le dossier data/ du projet "
                 f"et utilisez le chemin /data/nom_du_fichier.csv)")

    csv.field_size_limit(10_000_000)
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        echantillon = f.read(64_000)
        f.seek(0)
        try:
            dialecte = csv.Sniffer().sniff(echantillon, delimiters=",;\t|")
        except csv.Error:
            dialecte = csv.excel
        lecteur = csv.DictReader(f, dialect=dialecte)
        entetes = lecteur.fieldnames or []
        col = {
            "titre": trouver_colonne(entetes, "titre", args.col_titre),
            "resume": trouver_colonne(entetes, "resume", args.col_resume),
            "annee": trouver_colonne(entetes, "annee", args.col_annee),
            "genres": trouver_colonne(entetes, "genres", args.col_genres),
            "popularite": trouver_colonne(entetes, "popularite", args.col_popularite),
            "mots_cles": trouver_colonne(entetes, "mots_cles", None),
            "id": trouver_colonne(entetes, "id", None),
        }
        print("Colonnes utilisées :")
        for k, v in col.items():
            print(f"  {k:11} ← {v if v else '(absente)'}")
        credits = {}
        if not args.sans_credits:
            chemin_credits = args.credits
            if not chemin_credits:
                voisins = [c for c in glob.glob(os.path.join(os.path.dirname(os.path.abspath(args.csv)), "*credits*.csv"))
                           if os.path.abspath(c) != os.path.abspath(args.csv)]
                chemin_credits = voisins[0] if voisins else None
            if chemin_credits and col["id"]:
                credits = lire_credits(chemin_credits)
                print(f"  {'crédits':11} ← {os.path.basename(chemin_credits)} ({len(credits)} films)")
        if not col["titre"] or not col["resume"]:
            sys.exit(f"\nIl faut au moins une colonne titre et une colonne résumé.\n"
                     f"Colonnes du fichier : {', '.join(entetes)}\n"
                     f"Précisez-les avec --col-titre et --col-resume.")

        films, ignores, vus = [], 0, set()
        for ligne in lecteur:
            titre = (ligne.get(col["titre"]) or "").strip()
            resume = " ".join((ligne.get(col["resume"]) or "").split())
            if not titre or len(resume) < 40:  # sans résumé, pas de vecteur intéressant
                ignores += 1
                continue
            annee = lire_annee(ligne.get(col["annee"], "")) if col["annee"] else 0
            if (titre.lower(), annee) in vus:  # doublons
                ignores += 1
                continue
            vus.add((titre.lower(), annee))
            films.append({
                "titre": titre, "titre_original": titre, "annee": annee,
                "genres": lire_genres(ligne.get(col["genres"], "")) if col["genres"] else [],
                "resume": resume[:2000], "affiche": "",
                "popularite": lire_nombre(ligne.get(col["popularite"], 0)) if col["popularite"] else 0.0,
                "mots_cles": lire_noms(ligne.get(col["mots_cles"], ""))[:6] if col["mots_cles"] else [],
                "realisateur": credits.get(str(ligne.get(col["id"], "")), ("", []))[0] if credits else "",
                "acteurs": credits.get(str(ligne.get(col["id"], "")), ("", []))[1] if credits else [],
            })

    if col["popularite"]:
        films.sort(key=lambda f: -f["popularite"])
    films = films[: args.limite]
    for i, f in enumerate(films, start=1):
        f["id"] = i
        if not col["popularite"]:
            f["popularite"] = float(len(films) - i)

    with open(args.sortie, "w", encoding="utf-8") as out:
        for f in films:
            out.write(json.dumps(f, ensure_ascii=False) + "\n")
    sans_genre = sum(1 for f in films if not f["genres"])
    if credits:
        print(f"Réalisateur trouvé pour {sum(1 for f in films if f['realisateur'])} films.")
    print(f"\n{len(films)} films écrits dans {args.sortie} ({ignores} lignes ignorées : "
          f"sans résumé ou en double ; {sans_genre} films sans genre).")
    print("Étape suivante : python scripts/charger.py")


if __name__ == "__main__":
    main()
