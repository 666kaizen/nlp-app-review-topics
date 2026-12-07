"""Vorverarbeitung.

Gemeinsamer Schritt (beide Pipelines):  ``text_light``
    leere Einträge, Duplikate, URLs/Sonderzeichen, Mindestlänge, Sprache.
Nur klassische Pipeline:  ``text_clean``
    Kleinschreibung, Lemmatisierung (spaCy), Stoppwörter (NLTK, ohne Negationen), App-Namen.
"""
import re

import nltk
import pandas as pd
import spacy
from langdetect import DetectorFactory, LangDetectException, detect
from nltk.corpus import stopwords

import config

DetectorFactory.seed = config.LANGDETECT_SEED

URL_RE = re.compile(r"https?://\S+|www\.\S+")
DISALLOWED_RE = re.compile(r"[^\w\s.,!?'\-:;()/%&$+]|_")
WS_RE = re.compile(r"\s+")
CONTRACTIONS = [
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"n't\b"), " not"),
]
NON_LETTER_RE = re.compile(r"[^a-z\s]")


def light_clean(text: str) -> str:
    """URLs und Sonderzeichen (inkl. Emojis) entfernen, Groß-/Kleinschreibung bleibt."""
    text = text.replace("\u2019", "'").replace("`", "'")
    text = URL_RE.sub(" ", text)
    text = DISALLOWED_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def detect_language(text: str) -> str:
    try:
        return detect(text[:500])
    except LangDetectException:
        return "unknown"


def build_stopwords() -> set:
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = set(stopwords.words("english"))
    words -= config.KEEP_STOPWORDS
    words |= config.DOMAIN_STOPWORDS
    return words


LEMMA_FIXES = {"datum": "data"}   # spaCy lemmatisiert "data" fälschlich zu "datum"


def _prepare_for_lemmas(text: str) -> str:
    text = text.lower().replace("no longer", "nolonger")   # sonst "no long" nach Lemmatisierung
    text = text.replace("latest", "newest")                # spaCy: "latest" -> "late"
    for pattern, repl in CONTRACTIONS:
        text = pattern.sub(repl, text)
    return WS_RE.sub(" ", NON_LETTER_RE.sub(" ", text)).strip()


def normalize_for_tfidf(texts, batch_size: int = 256):
    """Kleinschreibung, Lemmatisierung, Stoppwort- und App-Namen-Entfernung."""
    nlp = spacy.load(config.SPACY_MODEL, disable=["parser", "ner"])
    stop = build_stopwords()
    app_tokens = config.APP_NAME_TOKENS
    prepared = (_prepare_for_lemmas(t) for t in texts)
    out = []
    for doc in nlp.pipe(prepared, batch_size=batch_size):
        tokens = []
        for tok in doc:
            lemma = LEMMA_FIXES.get(tok.lemma_.lower(), tok.lemma_.lower())
            if not tok.is_alpha or len(lemma) < 2:
                continue
            if lemma in stop or tok.lower_ in stop or lemma in app_tokens:
                continue
            tokens.append(lemma)
        out.append(" ".join(tokens))
    return out


def run_preprocessing(df: pd.DataFrame, sample_size=None):
    """Gibt (bereinigter DataFrame, Protokoll der Zeilenzahlen) zurück."""
    log = {"total_reviews": int(len(df))}

    d = df[df["score"].isin(config.NEGATIVE_SCORES)].copy()
    log["negative_reviews"] = int(len(d))

    d["content"] = d["content"].fillna("").astype(str)
    d = d[d["content"].str.strip() != ""]
    log["after_empty_removed"] = int(len(d))

    key = d["content"].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    d = d[~key.duplicated(keep="first")]
    log["after_duplicates_removed"] = int(len(d))

    d["text_light"] = d["content"].map(light_clean)
    d = d[d["text_light"].str.split().str.len() >= config.MIN_WORDS]
    log[f"after_min_{config.MIN_WORDS}_words"] = int(len(d))

    if sample_size and sample_size < len(d):
        d = d.sample(n=sample_size, random_state=config.SEED)
        log["sampled_to"] = int(len(d))

    d["lang"] = d["text_light"].map(detect_language)
    log["language_counts_top5"] = d["lang"].value_counts().head(5).to_dict()
    d = d[d["lang"] == config.LANGUAGE]
    log["after_language_filter"] = int(len(d))

    d["text_clean"] = normalize_for_tfidf(d["text_light"].tolist())
    d = d[d["text_clean"].str.split().str.len() >= 2]
    log["after_empty_clean_removed"] = int(len(d))

    d = d.rename_axis("review_id").reset_index()
    cols = ["review_id", "tag", "appName", "score", "thumbsUpCount", "at", "text_light", "text_clean"]
    return d[cols], log
