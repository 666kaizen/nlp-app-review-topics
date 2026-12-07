"""Schneller Funktionstest ohne Modell-Download.

Ersetzt die Satz-Embeddings durch eine TF-IDF/SVD-Projektion, um die Schritte
UMAP -> HDBSCAN -> c-TF-IDF -> Evaluation auf Lauffähigkeit zu prüfen.
Die Themenqualität dieses Tests ist NICHT aussagekräftig.

Aufruf (nach `python run_pipeline.py preprocess --sample 5000`):
    python tests/smoke_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

import config
from src import classical, evaluate, semantic

df = pd.read_csv(config.PROCESSED_PATH)
tokens = [t.split() for t in df["text_clean"]]
matrix, _ = classical.build_tfidf(df["text_clean"])
fake_embeddings = normalize(TruncatedSVD(64, random_state=config.SEED).fit_transform(matrix))

reduced = semantic.reduce_embeddings(fake_embeddings)
model, topics = semantic.fit_bertopic(df["text_clean"].tolist(), reduced, min_cluster_size=30)
ids = sorted(t for t in set(topics) if t != -1)
terms = semantic.topic_terms(model, ids)
print(f"Themen: {len(ids)}, Ausreißer: {np.mean(topics == -1):.1%}")
print("c_v:", round(evaluate.coherence_cv(terms, tokens), 4))
print(evaluate.topic_table(topics, terms, topic_ids=ids).head(5).to_string())
print(evaluate.sample_reviews(df, topics).head(3).to_string())
nmf_assign = classical.dominant_topic(classical.fit_nmf(matrix, 10)[1])
print("NMI:", round(evaluate.pipeline_agreement(nmf_assign, topics)["nmi"], 3))
print("Smoke-Test OK")
