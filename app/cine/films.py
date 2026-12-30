"""Lecture du catalogue de films et regroupement des genres en « familles »."""
from __future__ import annotations

import json
import os

from . import config

# Familles affichées sur la carte (ordre = priorité quand un film a plusieurs genres)
FAMILLES = [
    ("Animation", "#5fbf7f", {"Animation"}),
    ("Horreur", "#d9433b", {"Horreur"}),
    ("SF & fantastique", "#5aa9e6", {"Science-Fiction", "Fantastique"}),
    ("Romance", "#e27aa8", {"Romance"}),
    ("Comédie", "#b07fe0", {"Comédie"}),
    ("Thriller & crime", "#e0884a", {"Thriller", "Crime", "Mystère"}),
    ("Action & aventure", "#e8b84a", {"Action", "Aventure", "Western", "Guerre"}),
    ("Drame", "#c9b79c", {"Drame", "Histoire", "Musique", "Familial"}),
    ("Autre", "#6f665b", set()),
]
NOMS_FAMILLES = [f[0] for f in FAMILLES]

# Genres TMDB (identifiants stables) -> noms français
GENRES_TMDB = {
    28: "Action", 12: "Aventure", 16: "Animation", 35: "Comédie", 80: "Crime",
    99: "Documentaire", 18: "Drame", 10751: "Familial", 14: "Fantastique",
    36: "Histoire", 27: "Horreur", 10402: "Musique", 9648: "Mystère",
    10749: "Romance", 878: "Science-Fiction", 10770: "Téléfilm", 53: "Thriller",
    10752: "Guerre", 37: "Western",
}


def famille(genres: list[str]) -> str:
    g = set(genres)
    for nom, _, ensemble in FAMILLES:
        if g & ensemble:
            return nom
    return "Autre"


def chemin_catalogue() -> tuple[str, bool]:
    """Renvoie (chemin, est_tmdb). Utilise TMDB si films.jsonl existe."""
    tmdb = os.path.join(config.DATA_DIR, "films.jsonl")
    if os.path.exists(tmdb):
        return tmdb, True
    return os.path.join(config.DATA_DIR, "films_secours.jsonl"), False


def charger_catalogue() -> tuple[list[dict], bool]:
    chemin, est_tmdb = chemin_catalogue()
    films = []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            if ligne.strip():
                d = json.loads(ligne)
                d["famille"] = famille(d.get("genres", []))
                films.append(d)
    return films, est_tmdb


def texte_a_encoder(film: dict) -> str:
    """Le texte transformé en vecteur : titre + résumé (+ réalisateur, acteurs, mots-clés s'ils existent)."""
    t = f"{film['titre']}. {film['resume']}"
    if film.get("realisateur"):
        t += f" Réalisé par {film['realisateur']}."
    if film.get("acteurs"):
        t += f" Avec {', '.join(film['acteurs'])}."
    if film.get("mots_cles"):
        t += f" Thèmes : {', '.join(film['mots_cles'])}."
    return t


MOTS_EN = {"the", "and", "of", "his", "her", "a", "to", "is", "with", "who"}
MOTS_FR = {"le", "la", "les", "et", "des", "un", "une", "du", "qui", "dans"}


def langue_catalogue(films: list[dict]) -> str:
    """« en » ou « fr », d'après les mots les plus courants des résumés."""
    import re
    en = fr = 0
    for f in films[:500]:
        for m in re.findall(r"\w+", f["resume"].lower()):
            en += m in MOTS_EN
            fr += m in MOTS_FR
    return "en" if en > fr else "fr"
