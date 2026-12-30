"""Configuration lue dans les variables d'environnement (voir .env.example)."""
import os


def _env(nom: str, defaut: str) -> str:
    return os.environ.get(nom, defaut)


# Bases de données
PG_DSN = _env("PG_DSN", "postgresql://cine:cine@postgres:5432/cine")
CH_HOST = _env("CH_HOST", "clickhouse")
CH_PORT = int(_env("CH_PORT", "8123"))
CH_USER = _env("CH_USER", "cine")
CH_PASSWORD = _env("CH_PASSWORD", "cine")
CH_DB = _env("CH_DB", "cine")

# Modèle d'embedding (gratuit, multilingue, 384 dimensions, tourne sur CPU)
MODELE = _env("MODELE", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
# "sentence-transformers" (normal) ou "factice" (tests sans réseau, résultats sans intérêt)
ENCODEUR = _env("ENCODEUR", "sentence-transformers")

# Dossiers
DATA_DIR = _env("DATA_DIR", "/data")
PRESENTATION_DIR = _env("PRESENTATION_DIR", "/presentation")

# Adresse publique de la démo (pour le QR code)
PUBLIC_URL = _env("PUBLIC_URL", "").rstrip("/")
TUNNEL_METRICS = _env("TUNNEL_METRICS", "http://tunnel:2000")

# TMDB
TMDB_TOKEN = _env("TMDB_TOKEN", "")

# Paramètres HNSW communs aux deux bases (pour une comparaison équitable)
HNSW_M = int(_env("HNSW_M", "16"))
HNSW_EF_CONSTRUCTION = int(_env("HNSW_EF_CONSTRUCTION", "64"))

# Requête de la bande-annonce (slides 2-3)
REQUETE_BANDE_ANNONCE = _env(
    "REQUETE_BANDE_ANNONCE",
    "un film où un homme entre dans les rêves des autres pour voler des idées",
)
