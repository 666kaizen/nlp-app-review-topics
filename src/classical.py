"""Klassische Pipeline: TF-IDF (mit Bigrammen) + Non-negative Matrix Factorization."""
import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

import config


def build_tfidf(texts):
    vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
    matrix = vectorizer.fit_transform(texts)
    return matrix, vectorizer


def fit_nmf(matrix, n_components: int):
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        random_state=config.SEED,
        max_iter=config.NMF_MAX_ITER,
    )
    doc_topic = model.fit_transform(matrix)      # Dokument-Thema-Gewichte (W)
    return model, doc_topic                        # model.components_ = Thema-Term-Gewichte (H)


def top_terms(components, vocabulary, n: int = config.TOP_N_TERMS):
    return [[vocabulary[i] for i in np.argsort(row)[::-1][:n]] for row in components]


def dominant_topic(doc_topic):
    return doc_topic.argmax(axis=1)
