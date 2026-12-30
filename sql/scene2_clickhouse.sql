-- SCÈNE 2, version console clickhouse-client (alternative à scripts/scene2.py)
--   docker compose exec clickhouse clickhouse-client -u cine --password cine -d cine
-- puis copiez-collez les blocs un par un (le temps s'affiche après chaque requête).

-- Bande-annonce : la recherche par mots-clés
SELECT titre FROM films WHERE resume LIKE '%rêve%' AND resume LIKE '%voler des idées%';

-- 1. Recherche EXACTE (index désactivé) : regardez « Granules » dans EXPLAIN
EXPLAIN indexes = 1
WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre FROM films ORDER BY cosineDistance(embedding, q) LIMIT 10
SETTINGS use_skip_indexes = 0;

WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre, round(1 - cosineDistance(embedding, q), 3) AS similarite
FROM films ORDER BY cosineDistance(embedding, q) LIMIT 10
SETTINGS use_skip_indexes = 0;

-- 2. Avec l'index HNSW : « Skip / Name: idx_embedding » apparaît dans EXPLAIN
EXPLAIN indexes = 1
WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre FROM films ORDER BY cosineDistance(embedding, q) LIMIT 10;

WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre, round(1 - cosineDistance(embedding, q), 3) AS similarite
FROM films ORDER BY cosineDistance(embedding, q) LIMIT 10;

-- 3. Le curseur (défaut 256)
WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre FROM films ORDER BY cosineDistance(embedding, q) LIMIT 10
SETTINGS hnsw_candidate_list_size_for_search = 10;

-- 4. Le piège du filtre : combien de lignes sur 10 ?
WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre, annee FROM films WHERE annee < 1990
ORDER BY cosineDistance(embedding, q) LIMIT 10;

-- 4 bis. On demande 50 fois plus de candidats à l'index avant de filtrer
WITH (SELECT embedding FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1) AS q
SELECT titre, annee FROM films WHERE annee < 1990
ORDER BY cosineDistance(embedding, q) LIMIT 10
SETTINGS vector_search_postfilter_multiplier = 50;

-- Bonus : l'index sur le disque
SELECT name, type_full, formatReadableSize(data_compressed_bytes) AS taille
FROM system.data_skipping_indices WHERE table = 'films';
