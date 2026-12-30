-- SCÈNE 2, version console psql (alternative à scripts/scene2.py)
--   docker compose exec postgres psql -U cine -d cine -f /sql/scene2_pgvector.sql
-- Le script s'arrête entre chaque étape : appuyez sur Entrée.

\pset pager off
\timing on
\echo
\echo '=== Bande-annonce : la recherche par mots-clés ==='
SELECT titre FROM films WHERE resume LIKE '%rêve%' AND resume LIKE '%voler des idées%';
\prompt 'Entrée pour continuer… ' x

-- Le vecteur de référence : celui d'Inception (gardé dans la variable :q)
SELECT embedding AS q FROM films WHERE titre ILIKE 'Inception%' ORDER BY popularite DESC LIMIT 1 \gset

\echo
\echo '=== 1. Recherche EXACTE (index désactivé) ==='
SET enable_indexscan = off;
EXPLAIN (ANALYZE, COSTS OFF)
SELECT titre FROM films ORDER BY embedding <=> :'q' LIMIT 10;
SELECT titre, round((1 - (embedding <=> :'q'))::numeric, 3) AS similarite
FROM films ORDER BY embedding <=> :'q' LIMIT 10;
RESET enable_indexscan;
\prompt 'Entrée pour continuer… ' x

\echo
\echo '=== 2. Avec l index HNSW ==='
EXPLAIN (ANALYZE, COSTS OFF)
SELECT titre FROM films ORDER BY embedding <=> :'q' LIMIT 10;
SELECT titre, round((1 - (embedding <=> :'q'))::numeric, 3) AS similarite
FROM films ORDER BY embedding <=> :'q' LIMIT 10;
\prompt 'Entrée pour continuer… ' x

\echo
\echo '=== 3. Le curseur ef_search (défaut 40) ==='
SET hnsw.ef_search = 10;
SELECT titre FROM films ORDER BY embedding <=> :'q' LIMIT 10;
SET hnsw.ef_search = 200;
SELECT titre FROM films ORDER BY embedding <=> :'q' LIMIT 10;
RESET hnsw.ef_search;

\echo
\echo '=== 4. Le piège du filtre : combien de lignes sur 10 ? ==='
SELECT titre, annee FROM films
WHERE annee < 1990
ORDER BY embedding <=> :'q' LIMIT 10;
\prompt 'Entrée pour continuer… ' x

\echo '=== 4 bis. Avec le parcours itératif (pgvector 0.8) ==='
SET hnsw.iterative_scan = relaxed_order;
SELECT titre, annee FROM films
WHERE annee < 1990
ORDER BY embedding <=> :'q' LIMIT 10;
RESET hnsw.iterative_scan;
