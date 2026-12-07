"""Zentrale Parameter der Analyse (alle Werte werden im Bericht dokumentiert)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "health_fitness_app_reviews.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "reviews_clean.csv"
RESULTS_DIR = ROOT / "results"

# --- Reproduzierbarkeit -------------------------------------------------
SEED = 42              # NMF, UMAP, Sampling
LANGDETECT_SEED = 0    # langdetect ist ohne festen Seed nicht deterministisch

# --- Auswahl und Vorverarbeitung ---------------------------------------
NEGATIVE_SCORES = (1, 2)   # 1-2 Sterne = "Beschwerden"
MIN_WORDS = 3              # Texte mit weniger Wörtern werden entfernt
LANGUAGE = "en"
SPACY_MODEL = "en_core_web_sm"

# Negationen bleiben erhalten (tragen bei Beschwerden Bedeutung: "not working")
KEEP_STOPWORDS = {"no", "nor", "not", "never"}
# domänenspezifische Stoppwörter
DOMAIN_STOPWORDS = {"app", "apps", "application"}
# Markennamen (verhindern Themen, die nur aus App-Namen bestehen)
APP_NAME_TOKENS = {
    "fitbit", "garmin", "google", "samsung", "zepp", "calm", "cronometer",
    "fatsecret", "myfitnesspal", "yazio", "adidas", "endomondo", "mapmyrun",
    "nike", "strava", "clue", "glow", "bodybuilding", "fitbod", "freeletics",
    "stronglifts",
}

# --- Klassische Pipeline: TF-IDF + NMF ----------------------------------
TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=10, max_df=0.5, sublinear_tf=True)
NMF_K_RANGE = [5, 8, 10, 12, 15, 20]
NMF_MAX_ITER = 500
TOP_N_TERMS = 10

# --- Semantische Pipeline: Embeddings + UMAP + HDBSCAN + BERTopic -------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
UMAP_PARAMS = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
MIN_CLUSTER_SIZES = [30, 50, 100, 150]
HDBSCAN_MIN_SAMPLES = 10

# --- Evaluation ----------------------------------------------------------
N_SAMPLES_PER_TOPIC = 5    # Rezensionen je Thema für die manuelle Prüfung
