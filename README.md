# CinéVecteur — les bases de données vectorielles, au cinéma

Présentation de veille technologique (Polytech Grenoble, INFO5) et démonstration
**PostgreSQL + pgvector** contre **ClickHouse** sur un catalogue de films en français.
Tout tourne en local avec Docker, gratuitement, sur un PC de 16 Go.

```
cinevecteur/
├── presentation/      la présentation reveal.js (index.html), fonctionne hors ligne
├── app/               la démo : application web + scripts Python
│   ├── main.py            application web (téléphone + écran projeté)
│   ├── cine/              modèle d'embedding, accès aux deux bases, carte 2D
│   └── scripts/           telecharger_tmdb · charger · scene1 · scene2 · benchmark
├── sql/               version « console » de la scène 2 (psql et clickhouse-client)
├── data/              catalogue de secours (109 films) + données téléchargées
├── fiche/             fiche de synthèse au format MediaWiki (à envoyer avant la séance)
├── secours/           le plan B (vidéo, captures)
└── docker-compose.yml
```

---

## 1. Installation (une seule fois, ~15 min)

**Prérequis** : Docker Desktop (Windows / macOS) ou Docker Engine (Linux).
Pour le benchmark à 1 million de vecteurs, donnez **au moins 8 Go de mémoire** à Docker
(Docker Desktop › Settings › Resources).

```bash
cp .env.example .env              # puis collez votre jeton TMDB dans .env (voir ci-dessous)
docker compose up -d --build      # démarre Postgres, ClickHouse et l'application
```

**Jeton TMDB (gratuit)** : créez un compte sur themoviedb.org › Paramètres › API ›
demandez une clé (usage personnel / éducatif) et copiez le **« Jeton d'accès en lecture de l'API »**
dans `.env` : `TMDB_TOKEN=eyJ...`

```bash
docker compose exec app python scripts/telecharger_tmdb.py   # ~10 000 films, résumés en français (~5 min)
docker compose exec app python scripts/charger.py            # embeddings + carte + chargement des 2 bases (~5 min)
```

Sans jeton TMDB, `charger.py` utilise le **catalogue de secours** (109 films) : tout marche, en plus petit.

**Alternative à TMDB : un fichier CSV.** Mettez le CSV dans `data/`, puis :
```bash
docker compose exec app python scripts/importer_csv.py /data/mes_films.csv
docker compose exec app python scripts/charger.py
```
Il faut au minimum une colonne titre et une colonne résumé ; les noms courants
(`title`, `overview`, `titre`, `synopsis`, `genres`, `release_date`, `vote_count`…) sont reconnus seuls,
sinon : `--col-titre "…" --col-resume "…"`. Les 10 000 films les plus populaires sont gardés (`--limite`).
Des résumés en anglais marchent aussi : le modèle est multilingue.

**Jeu « TMDB 5000 » de Kaggle** (`tmdb_5000_movies.csv` + `tmdb_5000_credits.csv` dans `data/`) :
```bash
docker compose exec app python scripts/importer_csv.py /data/tmdb_5000_movies.csv
docker compose exec app python scripts/charger.py
```
Le fichier credits est détecté tout seul : réalisateur, 3 acteurs principaux et mots-clés sont ajoutés
au texte de chaque film (on peut chercher « un film de Nolan sur les rêves »). ~4 800 films, en anglais.
Au premier lancement, le modèle d'embedding (~500 Mo) est téléchargé puis gardé dans un volume Docker.

`charger.py` écrit aussi `presentation/donnees/carte.js` et `bande_annonce.js` :
la présentation affiche alors **votre vraie carte des films** et **les vrais résultats** de la bande-annonce.

## 2. Le benchmark (une fois, avant la présentation)

```bash
docker compose exec app python scripts/benchmark.py                   # films + 1 M vecteurs (~30 à 60 min)
docker compose exec app python scripts/benchmark.py --taille 200000   # version rapide (~5 à 10 min)
```

Il remplit automatiquement le tableau **« Le match en chiffres »** et dessine le graphique
**« Le compromis, mesuré »** (`presentation/donnees/resultats.js`). Détail : `data/resultats_benchmark.json`.
Il garde la table `bench` : la scène 2 peut ensuite être rejouée sur le million de vecteurs.

## 3. Le jour J

| Moment | Quoi | Commande / adresse |
|---|---|---|
| Avant | Démarrer tout | `docker compose up -d` |
| Avant | Ouvrir la présentation | http://localhost:8000/presentation/ |
| 8:30 | **Scène 1** · le modèle en direct | `docker compose exec app python scripts/scene1.py` |
| 18:00 | **Scène 2** · exact vs index, piège du filtre | `docker compose exec app python scripts/scene2.py` |
| 21:00 | **Scène 3** · la salle propose, vous tapez | bouton « Ouvrir la démo » → http://localhost:8000/ecran |

- Dans les scènes 1 et 2, **Entrée** passe à l'étape suivante. Grossissez la police du terminal.
- Scène 2 sur 1 M de vecteurs : `scripts/scene2.py --table bench`. Autre film : `--film "Titanic"`.
  Si le filtre de l'étape 4 ne « mord » pas assez sur vos données : `--annee 1970`.
- Écran projeté : la salle lance ses idées à voix haute, vous les tapez dans le champ en bas puis **Entrée**.
  **/** aller dans le champ · **Échap** en sortir · **F** plein écran · **H** masque les textes · **C** efface la carte.
- Option : faire participer les téléphones avec le tunnel Cloudflare (`docker compose --profile tunnel up -d`,
  adresse dans `docker compose logs tunnel`, page téléphone = l'adresse elle-même). Non utilisé dans la présentation.
- Présentation : **S** vue orateur (notes et minutage de chacun) · **F** plein écran · **B** écran noir.

## 4. Envoyer avant la séance

- **Fiche MediaWiki** : `fiche/Vector_Databases.mediawiki`
- **PDF (< 2 Mo)** : dans Chrome, ouvrez `presentation/index.html?print-pdf` (ou
  http://localhost:8000/presentation/?print-pdf) › Imprimer › Enregistrer en PDF ›
  marges : aucune · graphiques d'arrière-plan : cochés. Le PDF fait environ 1,3 Mo.
  Faites-le **après** le benchmark pour que les chiffres y soient.

## 5. Ce qu'on a appris en construisant la démo (bon pour la partie critique)

- **Un index peut être ignoré sans prévenir.** Depuis Python, psycopg prépare automatiquement une
  requête après 5 exécutions ; Postgres passait alors à un plan « générique » qui n'utilisait plus
  l'index HNSW : même temps qu'une recherche exacte. Correction : `prepare_threshold=None`
  (`app/cine/bases.py`). Morale : toujours vérifier avec `EXPLAIN`.
- **Le piège du filtre** est bien réel dans les deux bases : « comme Inception ET sorti avant 1990 »
  peut renvoyer 0 résultat sur 10. Remèdes : `SET hnsw.iterative_scan = relaxed_order` (pgvector 0.8)
  et `SETTINGS vector_search_postfilter_multiplier = 50` (ClickHouse). Montré en direct dans la scène 2.
- **ClickHouse passe par HTTP** : sur une petite table, ses quelques millisecondes de transport
  dominent. Sur un million de vecteurs, c'est le calcul qui compte. Le temps serveur seul est dans
  `data/resultats_benchmark.json` (`index_ms_serveur`).
- **Réglages par défaut différents** : `ef_search` vaut 40 dans pgvector et 256 dans ClickHouse.
  Pour comparer équitablement, l'index est construit avec les mêmes paramètres (M = 16,
  ef_construction = 64, float32) et le graphique compare les deux à réglage égal.

## 6. En cas de problème

| Symptôme | Solution |
|---|---|
| `503 La démo n'est pas encore chargée` | lancez `scripts/charger.py` |
| L'écran affiche « La démo démarre… » | la base n'est pas chargée : `docker compose ps`, puis `scripts/charger.py` |
| Postgres : « could not resize shared memory segment » | `shm_size` dans `docker-compose.yml` (déjà à 2 Go) |
| Benchmark très lent ou arrêté | plus de mémoire pour Docker, ou `--taille 200000` |
| `port is already allocated` | changez le port concerné dans `.env` (`PG_PORT`, `CH_HTTP_PORT`, `CH_NATIVE_PORT`, `APP_PORT`) puis `docker compose up -d` |
| Repartir de zéro | `docker compose down -v` (supprime les bases et le modèle téléchargé) |

## Crédits

Modèle : `paraphrase-multilingual-MiniLM-L12-v2` (Sentence Transformers). Carte : UMAP.
Données : The Movie Database (TMDB). *Ce produit utilise l'API TMDB mais n'est ni approuvé ni certifié par TMDB.*
Les résumés du catalogue de secours ont été rédigés pour ce projet.
# VTSI
# VTSI
# Cinevecteur
# Cinevecteur
