# Themenextraktion aus negativen Health-&-Fitness-App-Rezensionen

Projekt „Data Analysis“ (DLBDSEDA02_D), IU Internationale Hochschule – Aufgabenstellung 1:
NLP-Techniken auf eine Textsammlung anwenden.

**Ziel:** Die häufigsten Probleme von Nutzern aus unstrukturierten Google-Play-Rezensionen
extrahieren (analog zu Bürgerbeschwerden an eine Verwaltung) und als Entscheidungsgrundlage
für App-Betreiber aufbereiten.

## Daten

Acharya, M. (2026). *180K health & fitness app reviews (23 apps)* [Datensatz]. Kaggle.
https://www.kaggle.com/datasets/mannacharya/180k-health-and-fitness-app-reviews-23-apps
(Download-Anleitung: `data/README.md`)

Analysiert wird die Textspalte `content`. `score` dient nur zur Auswahl negativer Rezensionen
(1–2 Sterne); `appName` und `tag` (Kategorie) dienen dem Vergleich der Ergebnisse, nicht als Modelleingabe.

## Methodik

```
negative Rezensionen (1–2 Sterne)
        │  leere Einträge, Duplikate, URLs/Sonderzeichen, < 3 Wörter, Sprache (langdetect)
        ▼
   text_light ──────────────────────────────┐
        │ Kleinschreibung, Lemmatisierung   │ Satz-Embeddings (all-MiniLM-L6-v2)
        │ (spaCy), Stoppwörter (NLTK, ohne  │
        │ Negationen), App-Namen            │ UMAP (5 Dimensionen)
        ▼                                   ▼
   text_clean                          HDBSCAN (min_cluster_size variiert)
        │ TF-IDF (Uni- + Bigramme)          │ c-TF-IDF (BERTopic)
        ▼                                   ▼
   NMF (Themenanzahl k variiert)       Themen + Ausreißer (-1)
        └──────────────┬────────────────────┘
                       ▼
   Evaluation: c_v-Kohärenz (gensim), manuelle Stichprobe, Rezensionsanteil je Thema,
   Ausreißeranteil (nur BERTopic), Übereinstimmung beider Verfahren (NMI)
```

Alle Parameter stehen zentral in `config.py`.

## Installation

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Ausführung

```bash
python run_pipeline.py preprocess      # Bereinigung -> data/processed/reviews_clean.csv
python run_pipeline.py nmf             # TF-IDF + NMF (Sweep über k)
python run_pipeline.py bertopic        # Embeddings + UMAP + HDBSCAN + BERTopic (Sweep über min_cluster_size)
python run_pipeline.py compare         # Vergleich beider Pipelines
python run_pipeline.py all             # alle Schritte nacheinander

python run_pipeline.py all --sample 5000          # schneller Testlauf
python run_pipeline.py nmf --nmf-k 10             # k manuell festlegen
python tests/smoke_test.py                        # Funktionstest ohne Modell-Download
```

Ergebnisse (CSV/JSON) liegen in `results/`: Sweep-Tabellen, Themen mit Rezensionsanteil und Top-Begriffen,
je 5 Beispielrezensionen pro Thema, Themenanteile je App und Kategorie, Protokoll der Vorverarbeitung.

## Reproduzierbarkeit

- Feste Zufallsstartwerte: NMF und UMAP (`SEED = 42`), `langdetect` (`DetectorFactory.seed = 0`); HDBSCAN ist deterministisch.
- Versionierte Abhängigkeiten in `requirements.txt`.
- Jeder Filterschritt wird in `results/preprocessing_log.json` mit Zeilenzahlen protokolliert.
- Embeddings werden zwischengespeichert (`results/embeddings_*.npy`, nicht im Repository).

## Entscheidungen und Grenzen

- **Mindestlänge drei Wörter:** entfernt sehr kurze Texte ohne Inhalt, verliert aber auch einige kurze, aussagekräftige Beschwerden („constantly crashes“).
- **Negationen bleiben erhalten**, „no longer“ wird als ein Token behandelt.
- **Sterne als Näherung:** 1–2 Sterne sind nicht automatisch eine Beschwerde; die Rezensenten sind selbstselektiert.
- **Lemmatisierung:** spaCy erzeugt vereinzelt Artefakte (z. B. „data“ → „datum“, korrigiert über `LEMMA_FIXES`).
- **Themenzahl:** die höchste c_v-Kohärenz ist ein Vorschlag, keine Entscheidung; die Themen werden zusätzlich manuell geprüft.

## Projektstruktur

```
config.py            zentrale Parameter
run_pipeline.py      Einstiegspunkt
src/preprocess.py    Bereinigung, Sprachfilter, Lemmatisierung
src/classical.py     TF-IDF + NMF
src/semantic.py      Embeddings, UMAP, HDBSCAN, BERTopic
src/evaluate.py      Kohärenz, Themenanteile, Stichproben, Vergleich
tests/smoke_test.py  Funktionstest
data/  results/      Daten (nicht versioniert) und Ergebnisse
```
