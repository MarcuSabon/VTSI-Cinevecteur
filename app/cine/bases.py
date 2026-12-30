"""Accès aux deux bases : PostgreSQL + pgvector et ClickHouse.

Les deux classes exposent les mêmes méthodes pour pouvoir les comparer à l'identique.
Les vecteurs sont normalisés et comparés avec la distance cosinus (0 = identique).
"""
from __future__ import annotations

import threading
import time
from typing import Iterable

import numpy as np

from . import config

COLONNES_FILMS = "id, titre, annee, famille"


def en_numpy(v) -> np.ndarray:
    """Convertit un vecteur renvoyé par pgvector (ou une liste) en tableau numpy float32."""
    if hasattr(v, "to_numpy"):
        v = v.to_numpy()
    return np.asarray(v, dtype=np.float32)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


# --------------------------------------------------------------------------- #
#  PostgreSQL + pgvector                                                      #
# --------------------------------------------------------------------------- #
class Postgres:
    nom = "PostgreSQL + pgvector"
    court = "pgvector"

    def __init__(self, dsn: str = config.PG_DSN):
        import psycopg
        from pgvector.psycopg import register_vector

        # prepare_threshold=None : pas de requêtes préparées automatiquement. Sinon, après
        # 5 exécutions, Postgres peut passer à un plan « générique » qui ignore l'index HNSW.
        self.conn = psycopg.connect(dsn, autocommit=True, prepare_threshold=None)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.verrou = threading.Lock()

    def version(self) -> str:
        pg = self.conn.execute("SHOW server_version").fetchone()[0].split()[0]
        v = self.conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        return f"PostgreSQL {pg} · pgvector {v}"

    # -- schéma ------------------------------------------------------------- #
    def creer_table_films(self, dim: int) -> None:
        self.conn.execute("DROP TABLE IF EXISTS films")
        self.conn.execute(f"""
            CREATE TABLE films (
                id int PRIMARY KEY, titre text, titre_original text, annee int,
                genres text[], famille text, resume text, affiche text,
                popularite real, x real, y real,
                embedding vector({dim})
            )""")

    def creer_table_bench(self, dim: int) -> None:
        self.conn.execute("DROP TABLE IF EXISTS bench")
        self.conn.execute(f"CREATE TABLE bench (id int PRIMARY KEY, embedding vector({dim}))")

    def copier(self, table: str, colonnes: list[str], types: list[str], lignes: Iterable[tuple]) -> None:
        """Insertion rapide avec COPY (format binaire)."""
        with self.conn.cursor() as cur:
            with cur.copy(f"COPY {table} ({', '.join(colonnes)}) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(types)
                for ligne in lignes:
                    cp.write_row(ligne)

    def nb_lignes(self, table: str) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    # -- index -------------------------------------------------------------- #
    def supprimer_index(self, table: str) -> None:
        self.conn.execute(f"DROP INDEX IF EXISTS {table}_embedding_hnsw")

    def creer_index(self, table: str, m: int = config.HNSW_M, efc: int = config.HNSW_EF_CONSTRUCTION) -> float:
        """Crée l'index HNSW et renvoie la durée en secondes."""
        self.supprimer_index(table)
        self.conn.execute("SET maintenance_work_mem = '2GB'")
        t0 = time.perf_counter()
        self.conn.execute(
            f"CREATE INDEX {table}_embedding_hnsw ON {table} "
            f"USING hnsw (embedding vector_cosine_ops) WITH (m = {m}, ef_construction = {efc})"
        )
        duree = time.perf_counter() - t0
        self.conn.execute(f"ANALYZE {table}")
        return duree

    def taille_index_mo(self, table: str) -> float:
        r = self.conn.execute(
            "SELECT pg_relation_size(to_regclass(%s))", (f"{table}_embedding_hnsw",)
        ).fetchone()[0]
        return (r or 0) / 1e6

    # -- recherche ---------------------------------------------------------- #
    def sql_recherche(self, table: str, colonnes: str, k: int, filtre: str | None = None) -> str:
        where = f"WHERE {filtre} " if filtre else ""
        return (f"SELECT {colonnes}, embedding <=> %(q)s AS distance FROM {table} {where}"
                f"ORDER BY embedding <=> %(q)s LIMIT {int(k)}")

    def chercher(self, q: np.ndarray, k: int = 10, table: str = "films",
                 colonnes: str = COLONNES_FILMS, exact: bool = False, ef: int | None = None,
                 filtre: str | None = None, iteratif: bool = False):
        """Renvoie (lignes, millisecondes). exact=True désactive l'index.
        filtre : condition SQL (WHERE) ; iteratif=True active le parcours itératif de pgvector 0.8,
        qui continue à explorer le graphe tant qu'il manque des résultats après le filtre."""
        sql = self.sql_recherche(table, colonnes, k, filtre)
        with self.verrou:
            t0 = time.perf_counter()
            with self.conn.transaction():
                if exact:
                    self.conn.execute("SET LOCAL enable_indexscan = off")
                if ef:
                    self.conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef)}")
                if iteratif:
                    self.conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                lignes = self.conn.execute(sql, {"q": q}).fetchall()
            return lignes, _ms(t0)

    def utilise_index(self, q: np.ndarray, table: str = "films", exact: bool = False) -> bool:
        sql = "EXPLAIN (COSTS OFF) " + self.sql_recherche(table, "id", 10)
        with self.verrou, self.conn.transaction():
            if exact:
                self.conn.execute("SET LOCAL enable_indexscan = off")
            plan = "\n".join(r[0] for r in self.conn.execute(sql, {"q": q}).fetchall())
        return f"{table}_embedding_hnsw" in plan


# --------------------------------------------------------------------------- #
#  ClickHouse                                                                 #
# --------------------------------------------------------------------------- #
class ClickHouse:
    nom = "ClickHouse"
    court = "ClickHouse"

    def __init__(self):
        import clickhouse_connect

        self.client = clickhouse_connect.get_client(
            host=config.CH_HOST, port=config.CH_PORT, username=config.CH_USER,
            password=config.CH_PASSWORD, database=config.CH_DB,
            autogenerate_session_id=False,
        )
        self.verrou = threading.Lock()
        self.dernier_ms_serveur = 0.0

    def version(self) -> str:
        return "ClickHouse " + self.client.command("SELECT version()")

    # -- schéma ------------------------------------------------------------- #
    def creer_table_films(self, dim: int) -> None:
        self.client.command("DROP TABLE IF EXISTS films")
        self.client.command(f"""
            CREATE TABLE films (
                id UInt32, titre String, titre_original String, annee UInt16,
                genres Array(String), famille LowCardinality(String), resume String,
                affiche String, popularite Float32, x Float32, y Float32,
                embedding Array(Float32),
                CONSTRAINT dim_ok CHECK length(embedding) = {dim}
            ) ENGINE = MergeTree ORDER BY id""")


    def creer_table_bench(self, dim: int) -> None:
        self.client.command("DROP TABLE IF EXISTS bench")
        self.client.command(
            "CREATE TABLE bench (id UInt32, embedding Array(Float32)) ENGINE = MergeTree ORDER BY id")


    def inserer(self, table: str, colonnes: list[str], donnees: list[list]) -> None:
        """donnees : une liste par colonne."""
        self.client.insert(table, donnees, column_names=colonnes, column_oriented=True)

    def optimiser(self, table: str) -> None:
        """Fusionne les morceaux (« parts ») de la table en un seul : un seul index HNSW."""
        self.client.command(f"OPTIMIZE TABLE {table} FINAL", settings={"receive_timeout": 3600})

    def nb_lignes(self, table: str) -> int:
        return int(self.client.command(f"SELECT count() FROM {table}"))

    # -- index -------------------------------------------------------------- #
    def supprimer_index(self, table: str) -> None:
        self.client.command(f"ALTER TABLE {table} DROP INDEX IF EXISTS idx_embedding",
                            settings={"mutations_sync": 2})

    def creer_index(self, table: str, m: int = config.HNSW_M, efc: int = config.HNSW_EF_CONSTRUCTION) -> float:
        """Crée et calcule l'index HNSW, renvoie la durée en secondes.

        Quantification 'f32' : les vecteurs sont gardés en float32 dans l'index,
        comme pgvector, pour une comparaison équitable (le défaut de ClickHouse est 'bf16').
        """
        dim = int(self.client.command(f"SELECT length(embedding) FROM {table} LIMIT 1"))
        self.supprimer_index(table)
        self.client.command(
            f"ALTER TABLE {table} ADD INDEX idx_embedding embedding "
            f"TYPE vector_similarity('hnsw', 'cosineDistance', {dim}, 'f32', {m}, {efc})")
        t0 = time.perf_counter()
        self.client.command(f"ALTER TABLE {table} MATERIALIZE INDEX idx_embedding",
                            settings={"mutations_sync": 2, "receive_timeout": 7200})
        return time.perf_counter() - t0

    def taille_index_mo(self, table: str) -> float:
        r = self.client.command(
            f"SELECT sum(data_compressed_bytes) FROM system.data_skipping_indices "
            f"WHERE database = currentDatabase() AND table = '{table}' AND name = 'idx_embedding'")
        return float(r or 0) / 1e6

    # -- recherche ---------------------------------------------------------- #
    def sql_recherche(self, table: str, colonnes: str, k: int, filtre: str | None = None) -> str:
        where = f"WHERE {filtre} " if filtre else ""
        return (f"SELECT {colonnes}, cosineDistance(embedding, {{q:Array(Float32)}}) AS distance "
                f"FROM {table} {where}ORDER BY cosineDistance(embedding, {{q:Array(Float32)}}) LIMIT {int(k)}")

    def _reglages(self, exact: bool, ef: int | None) -> dict:
        s = {}
        if exact:
            s["use_skip_indexes"] = 0
        if ef:
            s["hnsw_candidate_list_size_for_search"] = int(ef)
        return s

    def chercher(self, q: np.ndarray, k: int = 10, table: str = "films",
                 colonnes: str = COLONNES_FILMS, exact: bool = False, ef: int | None = None,
                 filtre: str | None = None, iteratif: bool = False):
        """iteratif=True : avec un filtre, l'index renvoie 50 fois plus de candidats avant filtrage
        (vector_search_postfilter_multiplier), pour ne pas finir avec moins de k résultats."""
        sql = self.sql_recherche(table, colonnes, k, filtre)
        reglages = self._reglages(exact, ef)
        if iteratif:
            reglages["vector_search_postfilter_multiplier"] = 50
        with self.verrou:
            t0 = time.perf_counter()
            res = self.client.query(sql, parameters={"q": q.tolist()}, settings=reglages)
            ms = _ms(t0)
            # temps de calcul côté serveur (sans le transport HTTP), pour information
            self.dernier_ms_serveur = int(res.summary.get("elapsed_ns", 0) or 0) / 1e6
            return res.result_rows, ms

    def utilise_index(self, q: np.ndarray, table: str = "films", exact: bool = False) -> bool:
        sql = "EXPLAIN indexes = 1 " + self.sql_recherche(table, "id", 10)
        with self.verrou:
            res = self.client.query(sql, parameters={"q": q.tolist()}, settings=self._reglages(exact, None))
        return "idx_embedding" in "\n".join(r[0] for r in res.result_rows)


def les_deux():
    return Postgres(), ClickHouse()
