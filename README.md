# Themenextraktion aus negativen Health-&-Fitness-App-Rezensionen

Projekt „Data Analysis“ (DLBDSEDA02_D), IU Internationale Hochschule – Aufgabenstellung 1:
NLP-Techniken auf eine Textsammlung anwenden.

**Ziel:** Die häufigsten Probleme von Nutzern aus unstrukturierten Google-Play-Rezensionen extrahieren
(analog zu Bürgerbeschwerden an eine Verwaltung) und als Entscheidungsgrundlage für App-Betreiber aufbereiten.

## Daten

Acharya, M. (2026). *180K health & fitness app reviews (23 apps)* [Datensatz]. Kaggle.
https://www.kaggle.com/datasets/mannacharya/180k-health-and-fitness-app-reviews-23-apps

Analysiert wird die Textspalte `content`. `score` dient nur zur Auswahl negativer Rezensionen (1–2 Sterne);
`appName` und `tag` dienen dem Vergleich der Ergebnisse, nicht als Modelleingabe.

## Methodik

Die Analyse läuft in vier Schritten:

1. **Auswahl und Bereinigung:** Verwendet werden nur negative Rezensionen (1–2 Sterne). Leere Einträge, Duplikate, Texte unter drei Wörtern und nicht-englische Rezensionen (`langdetect`) werden entfernt, URLs und Sonderzeichen mit regulären Ausdrücken bereinigt (`pandas`, `re`).
2. **Klassische Pipeline:** Der Text wird kleingeschrieben, lemmatisiert (`spaCy`) und von Stoppwörtern (`NLTK`, Negationen bleiben erhalten) und App-Namen befreit. Daraus entsteht eine TF-IDF-Matrix mit Uni- und Bigrammen (`scikit-learn`), die mit NMF in Themen zerlegt wird. Die Themenanzahl k wird variiert.
3. **Semantische Pipeline:** Aus dem leicht bereinigten Text berechnet `sentence-transformers` Satz-Embeddings (all-MiniLM-L6-v2). UMAP reduziert sie, HDBSCAN bildet Cluster, BERTopic beschreibt die Cluster mit c-TF-IDF. Der Parameter `min_cluster_size` wird variiert.
4. **Bewertung und Vergleich:** c_v-Kohärenz (`gensim`), manuelle Stichprobe von je fünf Rezensionen pro Thema, Rezensionsanteil je Thema, Ausreißeranteil (nur BERTopic) und Übereinstimmung beider Verfahren (NMI).

Alle Parameter stehen zentral in `config.py`.

### Vorverarbeitung (Protokoll: `results/preprocessing_log.json`)

| Schritt | Verbleibende Rezensionen |
|---|---|
| Alle Rezensionen | 180.754 |
| Negativ (1–2 Sterne) | 62.573 |
| Ohne Leerzeilen (leere Einträge) | 62.566 |
| Ohne Duplikate | 61.817 |
| Mindestens drei Wörter | 61.026 |
| Nur englische Rezensionen (`langdetect`) | 59.614 |
| Nach Normalisierung (mind. 2 Token) | 59.492 |

Gemeinsamer Schritt (`text_light`): URLs und Sonderzeichen werden mit regulären Ausdrücken (`re`) entfernt,
Groß-/Kleinschreibung und Satzzeichen bleiben für die Embeddings erhalten.
Klassische Pipeline (`text_clean`): Kleinschreibung, Lemmatisierung (spaCy `en_core_web_sm`), Stoppwörter (NLTK) **ohne Negationen**,
domänenspezifische Stoppwörter („app“) und App-Namen.

## Installation (Windows / VS Code)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1         
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Getestet mit Python 3.12.10. Der Rohdatensatz wird nicht mitgeliefert (siehe `data/README.md`).

## Ausführung

```powershell
python run_pipeline.py preprocess                  # Bereinigung -> data/processed/reviews_clean.csv
python run_pipeline.py nmf --nmf-k 12              # TF-IDF + NMF (Sweep über k, Ergebnisse für gewähltes k)
python run_pipeline.py bertopic --min-cluster-size 250 --nr-topics 13
                                                   # Embeddings + UMAP + HDBSCAN + BERTopic, Themen auf 12 reduziert
python run_pipeline.py compare                     # Vergleich beider Pipelines (NMI)
python run_pipeline.py all --sample 5000           # schneller Testlauf
```

Ohne `--nmf-k` bzw. `--min-cluster-size` wird die Einstellung mit der höchsten c_v-Kohärenz vorgeschlagen.
`--nr-topics N` führt BERTopic-Themen auf N−1 Themen zusammen (der Ausreißer-Topic zählt mit).
**Reihenfolge beachten:** `compare` vergleicht die zuletzt gelaufenen NMF- und BERTopic-Zuordnungen.

Ergebnisse (CSV/JSON) liegen in `results/`: Sweep-Tabellen, Themen mit Rezensionsanteil und Top-Begriffen,
je 5 Beispielrezensionen pro Thema (NMF: typische und zufällige, BERTopic: zufällige), Themenanteile je App und Kategorie.

## Parameter (`config.py`)

| Parameter | Wert |
|---|---|
| Zufallsstartwert (NMF, UMAP, Stichprobe) / `langdetect` | 42 / 0 |
| Mindestlänge | 3 Wörter |
| TF-IDF | Uni- + Bigramme, `min_df=10`, `max_df=0.5` |
| NMF | k ∈ {5, 8, 10, 12, 15, 20}, `init="nndsvda"` |
| Embedding-Modell | `sentence-transformers/all-MiniLM-L6-v2` |
| UMAP | 5 Dimensionen, `n_neighbors=15`, `min_dist=0.0`, Kosinus |
| HDBSCAN | `min_cluster_size` ∈ {100, 150, 200, 250}, `min_samples=10` |
| Bewertung | c_v-Kohärenz (Top-10-Begriffe), 5 Beispielrezensionen je Thema |

## Ergebnisse

Die Tabellen stammen aus den Dateien in `results/` (`nmf_sweep.csv`, `nmf_topics_k12.csv`, `bertopic_sweep.csv`,
`bertopic_topics_mcs250_n13.csv`, `pipeline_agreement.json`, `pipeline_crosstab.csv`). Die Benennung der Themen entstand nach
manueller Prüfung der Beispielrezensionen (`*_samples_*.csv`).

**NMF – Kohärenz je Themenanzahl und Anteil des Sammelthemas**

| k | 5 | 8 | 10 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|
| c_v | 0,639 | 0,622 | 0,621 | 0,616 | 0,605 | 0,619 |
| Sammelthema („use, like, year, make, go“) | 29,9 % | – | 17,3 % | 13,4 % | 22,0 % | – |

Die Kohärenz trennt kaum (0,60–0,64). Gewählt wurde k = 12: Dort ist das unspezifische Sammelthema am kleinsten, und die Themen sind
nach manueller Prüfung klar benennbar. Bei k = 5 vermischt ein Thema Updates, Anmeldung und Abstürze, bei k = 10 sind Anmeldung und Abstürze in einem Thema,
bei k = 15 wächst das Sammelthema und spaltet sich z. B. „nicht einmal …“ ab. Die Vergleichsdateien liegen als `nmf_*_k5/k10/k15` in `results/`.

**NMF, k = 12 – Themen (Anteil an den 59.492 Rezensionen)**

| Thema | Anteil |
|---|---|
| Sammelthema („App nicht genutzt“, allgemeine Ablehnung) | 13,4 % |
| Synchronisation Uhr–Handy | 11,4 % |
| Laufaufzeichnung, GPS, Distanz | 10,6 % |
| Anmeldung und Konto | 9,0 % |
| Bezahlschranke, Premium, Werbung | 8,7 % |
| Abstürze, App öffnet nicht, verschwendete Zeit | 8,5 % |
| Update-Probleme | 8,0 % |
| Tracking allgemein (Schlaf, Training, Aktivität) | 7,4 % |
| „funktioniert nicht“ (allgemein) | 6,9 % |
| Abo, Kündigung, Erstattung | 6,6 % |
| „nicht kostenlos“, Testversion | 4,8 % |
| Schrittzählung | 4,7 % |

**BERTopic – Sweep (c_v, Ausreißer)**

| min_cluster_size | Themen | Ausreißer | c_v |
|---|---|---|---|
| 100 | 77 | 34,0 % | 0,639 |
| 150 | 51 | 29,1 % | 0,637 |
| 200 | 38 | 28,2 % | 0,630 |
| 250 | 32 | 25,7 % | 0,638 |

Gewählt wurde `min_cluster_size = 250` (wenigste Themen und niedrigster Ausreißeranteil bei vergleichbarer Kohärenz), anschließend auf
12 Themen reduziert: c_v 0,611, Ausreißer 25,7 %. In einem Vorlauf kollabierte HDBSCAN bei `min_cluster_size` 300 und 500 auf zwei Themen
(0,2 % Ausreißer, c_v 0,47); diese Werte sind daher nicht im Sweep.

**BERTopic (reduziert, 12 Themen)**

| Thema | Anteil |
|---|---|
| Ausreißer (keinem Thema zugeordnet) | 25,7 % |
| Synchronisation und Verbindung (gemischt mit Ladeproblemen) | 10,5 % |
| Abo, Bezahlung, Werbung | 10,5 % |
| Ernährung und Kalorien (Eingabe, Barcode, Updates) | 9,1 % |
| Zyklus-Apps und Update-/Funktionsklagen (gemischt) | 8,2 % |
| Laufen, GPS und Trainingspläne | 7,2 % |
| Anmeldung und Konto | 7,0 % |
| Schrittzählung | 4,7 % |
| Training und Workout (gemischt) | 4,7 % |
| Schlaf und Wecker | 4,6 % |
| Kalorien-, Herzfrequenz- und Gesundheitsdaten (Berechtigungen) | 2,8 % |
| Laufaktivität, Aufzeichnung, Preise (gemischt) | 2,6 % |
| Meditation und Inhalte | 2,4 % |

Fünf der zwölf Themen sind nach der Stichprobenprüfung klar (Ernährung, Schrittzählung, Schlaf, Gesundheitsdaten, Meditation),
einige durch die Reduktion gemischt. Die Ausreißer sind überwiegend lange Rezensionen mit mehreren Problemen.

**Vergleich beider Pipelines.** NMI (NMF k = 12 gegen BERTopic mit 12 Themen, ohne Ausreißer, n = 44.232): 0,254.
Spezifische NMF-Themen finden sich in BERTopic wieder (Kreuztabelle `results/pipeline_crosstab.csv`): 77 % der Rezensionen zur Schrittzählung,
68 % zum Abo, 67 % zur Synchronisation und 64 % zur Laufaufzeichnung liegen im jeweils passenden BERTopic-Thema; die unspezifischen NMF-Themen
verteilen sich breit. BERTopic gliedert stärker nach App-Typ: Das stärkste Thema je Kategorie umfasst bei BERTopic 27–64 % der Rezensionen
(z. B. Schlaf 64 %, Zyklus-Apps 53 %), bei NMF 16–40 %. NMF liefert die klareren Beschwerdearten, BERTopic ergänzt mit app- und funktionsbezogenen Themen.

## Entscheidungen und Grenzen

- **Mindestlänge drei Wörter:** entfernt sehr kurze Texte ohne Inhalt (ca. 2 % der negativen Rezensionen), verliert aber auch einzelne kurze, aussagekräftige Beschwerden („constantly crashes“).
- **Negationen bleiben erhalten**, „no longer“ wird als ein Token behandelt, „latest“ wird zu „newest“ (spaCy macht daraus sonst „late“), „data“ wird nicht zu „datum“ lemmatisiert (`LEMMA_FIXES`).
- **App-Namen** werden über eine feste Liste in `config.py` entfernt (auch in lemmatisierter Form). Sie enthält Namen, Abkürzungen und frühere Bezeichnungen
  (z. B. `runtastic`, `mfp`, `nrc`). Die Liste entstand durch Prüfung der Begriffe, die für einzelne Apps besonders typisch sind. Gerätenamen (z. B. Versa, Fenix) bleiben bewusst erhalten, da sie für Synchronisationsprobleme relevant sind.
- **c-TF-IDF:** Die Filtergrenzen (`min_df`, `max_df`) bezogen sich zunächst auf Themen statt auf Rezensionen und führten zu Fehlern bzw. verzerrten Ergebnissen. Seitdem übernimmt BERTopic das Vokabular der TF-IDF-Pipeline.
- **Kohärenz:** Die c_v-Werte beider Verfahren liegen eng beieinander (0,60–0,64) und trennen kaum weshalb eine manuelle Prüfung entscheidend ist.
- **Ausreißer:** Bei BERTopic bleiben ca. 26 % der Rezensionen ohne Thema (in früheren Läufen 31–41 %).
- **Instabilität:** Läufe, die sich nur um eine einzelne Rezension unterschieden (59.494, 59.493, 59.492 Rezensionen), ergaben bei
  `min_cluster_size = 250` Ausreißeranteile von 35,5 %, 31,3 % und 25,7 % (bei 100: 41,0 %, 32,5 %, 34,0 %). UMAP und HDBSCAN reagieren also empfindlich auf kleinste Änderungen der Eingabe;
  die BERTopic-Zahlen sind als Tendenz zu lesen.
- **Sammelthema:** NMF erzeugt neben klaren Beschwerdearten ein Sammelthema aus allgemeinen Nutzungsklagen (13 % bei k = 12).
- **Sterne als Näherung:** 1–2 Sterne sind nicht automatisch eine Beschwerde

## Reproduzierbarkeit

- Feste Zufallsstartwerte: NMF und UMAP (`SEED = 42`), `langdetect` (`DetectorFactory.seed = 0`) und HDBSCAN ist deterministisch.
- Versionierte Abhängigkeiten in `requirements.txt`.
- Jeder Filterschritt wird in `results/preprocessing_log.json` mit Zeilenzahlen protokolliert.
- Embeddings werden zwischengespeichert (`results/embeddings_*.npy`, nicht im Repository)

## Projektstruktur

```
config.py            zentrale Parameter
run_pipeline.py      Einstiegspunkt
src/preprocess.py    Bereinigung, Sprachfilter, Lemmatisierung
src/classical.py     TF-IDF + NMF
src/semantic.py      Embeddings, UMAP, HDBSCAN, BERTopic
src/evaluate.py      Kohärenz, Themenanteile, Stichproben, Vergleich
data/  results/      Daten (nicht versioniert) und Ergebnisse
```

## Quellen

Acharya, M. (2026). *180K health & fitness app reviews (23 apps)* [Datensatz]. Kaggle. https://www.kaggle.com/datasets/mannacharya/180k-health-and-fitness-app-reviews-23-apps

Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*. arXiv. https://doi.org/10.48550/arXiv.2203.05794

Lee, D. D. & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature, 401*(6755), 788–791. https://doi.org/10.1038/44565

Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In K. Inui, J. Jiang, V. Ng & X. Wan (Hrsg.), *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)* (S. 3982–3992). Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410

Röder, M., Both, A. & Hinneburg, A. (2015). Exploring the space of topic coherence measures. In *Proceedings of the Eighth ACM International Conference on Web Search and Data Mining (WSDM '15)* (S. 399–408). ACM. https://doi.org/10.1145/2684822.2685324

sentence-transformers. (n.d.). *all-MiniLM-L6-v2* [Sprachmodell]. Hugging Face. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
