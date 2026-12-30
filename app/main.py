"""Application web de la démo en direct (scène 3).

  /                 page téléphone (le public tape une description de film)
  /ecran            écran projeté : la carte des films + les résultats des deux bases
  /presentation/    la présentation reveal.js (QR code automatique si le tunnel tourne)
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cine import config
from cine.bases import ClickHouse, Postgres
from cine.carte import placer_requete
from cine.films import FAMILLES, NOMS_FAMILLES
from cine.modele import encodeur

ICI = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ICI, "static")

app = FastAPI(title="CinéVecteur")
# La présentation ouverte en fichier local (file://) peut demander l'adresse du tunnel
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")
if os.path.isdir(config.PRESENTATION_DIR):
    app.mount("/presentation", StaticFiles(directory=config.PRESENTATION_DIR, html=True), name="presentation")

ETAT: dict = {}
ABONNES: set[asyncio.Queue] = set()
HISTORIQUE: deque = deque(maxlen=30)
DERNIER_ENVOI: dict[str, float] = {}
DELAI_PAR_PERSONNE = 3.0  # secondes entre deux recherches d'un même téléphone
MOTS_INTERDITS = [m.strip().lower() for m in os.environ.get("MOTS_INTERDITS", "").split(",") if m.strip()]


def preparer() -> bool:
    """Charge le modèle et la liste des films. Renvoie False si la base est encore vide."""
    if ETAT.get("pret"):
        return True
    try:
        ETAT.setdefault("enc", encodeur())
        ETAT.setdefault("pg", Postgres())
        ETAT.setdefault("ch", ClickHouse())
        lignes = ETAT["pg"].conn.execute(
            "SELECT id, titre, annee, famille, x, y FROM films ORDER BY id").fetchall()
    except Exception as e:  # base pas encore chargée : on réessaiera à la prochaine requête
        print(f"Pas encore prêt ({e.__class__.__name__}: {e}). Lancez scripts/charger.py.", flush=True)
        for cle in ("pg", "ch"):
            ETAT.pop(cle, None)
        return False
    ETAT["films"] = {r[0]: r for r in lignes}
    fam = {n: k for k, n in enumerate(NOMS_FAMILLES)}
    ETAT["carte"] = {
        "familles": [{"nom": n, "couleur": c} for n, c, _ in FAMILLES],
        "x": [round(r[4], 4) for r in lignes], "y": [round(r[5], 4) for r in lignes],
        "f": [fam.get(r[3], len(NOMS_FAMILLES) - 1) for r in lignes],
        "nb": len(lignes),
        "versions": {"pg": ETAT["pg"].version(), "ch": ETAT["ch"].version()},
    }
    # Échauffement : le 1er appel au modèle est lent, et ClickHouse charge son index HNSW
    # en mémoire à la 1re recherche (plusieurs centaines de ms). On le fait avant le public.
    q = ETAT["enc"].encode(["échauffement du modèle"])[0]
    for base in (ETAT["pg"], ETAT["ch"]):
        for _ in range(3):
            base.chercher(q, k=10)
    ETAT["pret"] = True
    print(f"CinéVecteur prêt : {len(lignes)} films chargés.", flush=True)
    return True


def exiger_pret():
    if not preparer():
        raise HTTPException(503, "La démo n'est pas encore chargée : lancez scripts/charger.py")


@asynccontextmanager
async def cycle_de_vie(_app):
    await run_in_threadpool(preparer)
    yield


app.router.lifespan_context = cycle_de_vie


# ------------------------------------------------------------------ pages --
@app.get("/")
def page_telephone():
    return FileResponse(os.path.join(STATIC, "telephone.html"))


@app.get("/ecran")
def page_ecran():
    return FileResponse(os.path.join(STATIC, "ecran.html"))


# -------------------------------------------------------------------- API --
@app.get("/api/sante")
def sante():
    return {"ok": True, "pret": preparer(), "films": len(ETAT.get("films", {}))}


@app.get("/api/carte")
def carte():
    exiger_pret()
    return ETAT["carte"]


@app.get("/api/url-publique")
def url_publique():
    """Adresse à mettre dans le QR code : PUBLIC_URL, sinon celle du tunnel Cloudflare."""
    if config.PUBLIC_URL:
        return {"url": config.PUBLIC_URL}
    try:
        h = requests.get(f"{config.TUNNEL_METRICS}/quicktunnel", timeout=1.5).json().get("hostname")
        if h:
            return {"url": f"https://{h}"}
    except Exception:
        pass
    return {"url": None}


class Recherche(BaseModel):
    texte: str
    source: str = "telephone"


def _rechercher(texte: str) -> dict:
    enc, pg, ch = ETAT["enc"], ETAT["pg"], ETAT["ch"]
    t0 = time.perf_counter()
    q = enc.encode([texte])[0]
    ms_modele = (time.perf_counter() - t0) * 1000
    res_pg, ms_pg = pg.chercher(q, k=10)
    res_ch, ms_ch = ch.chercher(q, k=10)

    def fmt(lignes):
        return [{"id": r[0], "titre": r[1], "annee": r[2], "famille": r[3],
                 "similarite": round(1 - float(r[4]), 3)} for r in lignes]

    films = ETAT["films"]
    voisins = [r for r in res_pg if r[0] in films]
    x, y = placer_requete([(films[r[0]][4], films[r[0]][5]) for r in voisins], [float(r[4]) for r in voisins])
    return {
        "texte": texte,
        "vecteur_debut": [round(float(v), 3) for v in q[:6]],
        "ms_modele": round(ms_modele, 1),
        "pg": {"ms": round(ms_pg, 2), "resultats": fmt(res_pg)},
        "ch": {"ms": round(ms_ch, 2), "resultats": fmt(res_ch)},
        "x": x, "y": y,
        "voisins_xy": [[films[r[0]][4], films[r[0]][5]] for r in voisins[:5]],
    }


@app.post("/api/recherche")
async def recherche(req: Recherche, request: Request):
    await run_in_threadpool(exiger_pret)
    texte = " ".join(req.texte.split())[:200]
    if len(texte) < 3:
        raise HTTPException(400, "Décrivez un film en quelques mots.")
    if any(m in texte.lower() for m in MOTS_INTERDITS):
        raise HTTPException(400, "Essayez une autre description 🙂")
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    if req.source != "ecran":
        maintenant = time.monotonic()
        if maintenant - DERNIER_ENVOI.get(ip, 0) < DELAI_PAR_PERSONNE:
            raise HTTPException(429, "Doucement ! Attendez quelques secondes 🎬")
        DERNIER_ENVOI[ip] = maintenant
    resultat = await run_in_threadpool(_rechercher, texte)
    resultat["source"] = req.source
    resultat["heure"] = time.strftime("%H:%M:%S")
    HISTORIQUE.append(resultat)
    message = json.dumps(resultat, ensure_ascii=False)
    for file in list(ABONNES):
        if file.qsize() < 50:
            file.put_nowait(message)
    return resultat


@app.get("/api/flux")
async def flux(request: Request):
    """Flux en direct (Server-Sent Events) pour l'écran projeté."""
    file: asyncio.Queue = asyncio.Queue()
    ABONNES.add(file)

    async def generateur():
        try:
            for ancien in list(HISTORIQUE)[-8:]:
                yield f"event: historique\ndata: {json.dumps(ancien, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(file.get(), timeout=15)
                    yield f"data: {msg}\n\n"
                except asyncio.TimeoutError:
                    yield ": rien\n\n"  # garde la connexion ouverte
        finally:
            ABONNES.discard(file)

    return StreamingResponse(generateur(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
