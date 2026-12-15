# Semantische Pipeline: Satz-Embeddings -> UMAP -> HDBSCAN -> c-TF-IDF (BERTopic)
from pathlib import Path

import numpy as np
from bertopic import BERTopic
from bertopic.dimensionality import BaseDimensionalityReduction
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

import config


def encode(texts, cache_path: Path, model_name: str = config.EMBEDDING_MODEL):
    # Satz-Embeddings berechnen (Cache auf Platte, da rechenintensiv)
    cache_path = Path(cache_path)
    if cache_path.exists():
        return np.load(cache_path)
    from sentence_transformers import SentenceTransformer  # erst hier importiert (schwere Abhängigkeit)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    np.save(cache_path, embeddings)
    return embeddings


def reduce_embeddings(embeddings):
    # UMAP einmal berechnen; für alle min_cluster_size-Werte wiederverwendet (fester Seed).
    umap_model = UMAP(random_state=config.SEED, **config.UMAP_PARAMS)
    return umap_model.fit_transform(embeddings)


def make_vectorizer(vocabulary=None):
    """Vektorisierer für die c-TF-IDF-Themenbeschreibung.

    c-TF-IDF arbeitet auf *Themen-Dokumenten* (alle Rezensionen eines Themas werden zu einem
    Dokument zusammengefasst). min_df/max_df würden sich daher auf Themen beziehen und bei
    wenigen Themen zu Fehlern führen. Stattdessen wird das Vokabular der TF-IDF-Pipeline
    übernommen (min_df=10, max_df=0.5 auf Rezensionsebene) und damit beide Verfahren vergleichbar.
    """
    return CountVectorizer(ngram_range=(1, 2), vocabulary=vocabulary)


def fit_bertopic(docs_clean, reduced_embeddings, min_cluster_size: int, vocabulary=None, nr_topics=None):
    # HDBSCAN-Clustering + c-TF-IDF-Themenbeschreibung auf vorverarbeitetem Text
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=config.HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    topic_model = BERTopic(
        umap_model=BaseDimensionalityReduction(),   # Reduktion wurde bereits berechnet
        hdbscan_model=hdbscan_model,
        vectorizer_model=make_vectorizer(vocabulary),
        top_n_words=config.TOP_N_TERMS,
        nr_topics=nr_topics,                        # ähnliche Themen auf diese Zahl zusammenführen
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(docs_clean, embeddings=reduced_embeddings)
    return topic_model, np.array(topics)


def topic_terms(topic_model, topic_ids):
    return [[w for w, _ in topic_model.get_topic(t)][: config.TOP_N_TERMS] for t in topic_ids]
