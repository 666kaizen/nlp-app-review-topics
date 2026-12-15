# Einstiegspunkt: führt Vorverarbeitung, beide Pipelines und den Vergleich aus

import argparse
import json

import numpy as np
import pandas as pd

import config
from src import classical, evaluate, preprocess


def _save(df: pd.DataFrame, name: str):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.RESULTS_DIR / name, index=False)


def load_clean() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_PATH)


def step_preprocess(args):
    raw = pd.read_csv(config.DATA_PATH)
    clean, log = preprocess.run_preprocessing(raw, sample_size=args.sample)
    config.PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.PROCESSED_PATH, index=False)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "preprocessing_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(json.dumps(log, indent=2, ensure_ascii=False))


def step_nmf(args):
    df = load_clean()
    tokens = [t.split() for t in df["text_clean"]]
    matrix, vectorizer = classical.build_tfidf(df["text_clean"])
    vocab = vectorizer.get_feature_names_out()
    print(f"TF-IDF-Matrix: {matrix.shape[0]} Dokumente x {matrix.shape[1]} Terme")

    sweep, fitted = [], {}
    for k in config.NMF_K_RANGE:
        model, doc_topic = classical.fit_nmf(matrix, k)
        terms = classical.top_terms(model.components_, vocab)
        cv = evaluate.coherence_cv(terms, tokens)
        sweep.append({"k": k, "coherence_cv": cv, "reconstruction_err": float(model.reconstruction_err_)})
        fitted[k] = (doc_topic, terms)
        print(f"k={k:>2}  c_v={cv:.4f}")
    sweep_df = pd.DataFrame(sweep)
    _save(sweep_df, "nmf_sweep.csv")

    k_final = args.nmf_k or int(sweep_df.loc[sweep_df["coherence_cv"].idxmax(), "k"])
    doc_topic, terms = fitted[k_final]
    assign = classical.dominant_topic(doc_topic)
    print(f"Gewähltes k = {k_final} (höchste c_v-Kohärenz; manuelle Prüfung der Themen nötig)")

    _save(evaluate.topic_table(assign, terms), f"nmf_topics_k{k_final}.csv")
    _save(evaluate.sample_reviews(df, assign, scores=doc_topic.max(axis=1)), f"nmf_samples_k{k_final}.csv")
    shares_tag = evaluate.share_by_group(assign, df["tag"]).round(4).reset_index()
    shares_app = evaluate.share_by_group(assign, df["appName"]).round(4).reset_index()
    _save(shares_tag, f"nmf_topic_share_by_category_k{k_final}.csv")
    _save(shares_app, f"nmf_topic_share_by_app_k{k_final}.csv")
    _save(pd.DataFrame({"review_id": df["review_id"], "nmf_topic": assign}), "nmf_assignments.csv")


def step_bertopic(args):
    from src import semantic  # BERTopic/UMAP erst bei Bedarf importieren

    df = load_clean()
    tokens = [t.split() for t in df["text_clean"]]
    emb_path = config.RESULTS_DIR / f"embeddings_{len(df)}.npy"
    config.RESULTS_DIR.mkdir(exist_ok=True)
    embeddings = semantic.encode(df["text_light"].tolist(), emb_path)
    reduced = semantic.reduce_embeddings(embeddings)

    _, tfidf_vectorizer = classical.build_tfidf(df["text_clean"])
    vocabulary = tfidf_vectorizer.vocabulary_      # gleiches Vokabular wie die klassische Pipeline

    sweep, fitted = [], {}
    for mcs in config.MIN_CLUSTER_SIZES:
        try:
            model, topics = semantic.fit_bertopic(df["text_clean"].tolist(), reduced, mcs, vocabulary)
        except ValueError as err:       # z.B. zu wenige Themen bei kleinen Stichproben
            print(f"min_cluster_size={mcs:>3}  übersprungen ({err})")
            continue
        ids = sorted(t for t in set(topics) if t != -1)
        terms = semantic.topic_terms(model, ids)
        cv = evaluate.coherence_cv(terms, tokens) if ids else float("nan")
        sweep.append({
            "min_cluster_size": mcs, "n_topics": len(ids),
            "outlier_share": float((topics == -1).mean()), "coherence_cv": cv,
        })
        fitted[mcs] = (topics, ids, terms)
        print(f"min_cluster_size={mcs:>3}  Themen={len(ids):>3}  Ausreißer={np.mean(topics == -1):.1%}  c_v={cv:.4f}")
    sweep_df = pd.DataFrame(sweep, columns=["min_cluster_size", "n_topics", "outlier_share", "coherence_cv"])
    _save(sweep_df, "bertopic_sweep.csv")

    valid = sweep_df.dropna(subset=["coherence_cv"]) if not sweep_df.empty else sweep_df
    if valid.empty:
        print("Kein gültiges BERTopic-Ergebnis (zu wenige Themen). Stichprobe vergrößern oder min_cluster_size senken.")
        return
    mcs_final = args.min_cluster_size or int(valid.loc[valid["coherence_cv"].idxmax(), "min_cluster_size"])
    topics, ids, terms = fitted[mcs_final]
    print(f"Gewählt: min_cluster_size = {mcs_final} (höchste c_v-Kohärenz; manuelle Prüfung nötig)")
    suffix = f"mcs{mcs_final}"
    if args.nr_topics:
        model, topics = semantic.fit_bertopic(df["text_clean"].tolist(), reduced, mcs_final, vocabulary, nr_topics=args.nr_topics)
        ids = sorted(t for t in set(topics) if t != -1)
        terms = semantic.topic_terms(model, ids)
        cv = evaluate.coherence_cv(terms, tokens)
        print(f"Themenreduktion auf {len(ids)} Themen: Ausreißer={np.mean(topics == -1):.1%}  c_v={cv:.4f}")
        suffix += f"_n{args.nr_topics}"

    _save(evaluate.topic_table(topics, terms, topic_ids=ids), f"bertopic_topics_{suffix}.csv")
    _save(evaluate.sample_reviews(df, topics), f"bertopic_samples_{suffix}.csv")
    _save(evaluate.share_by_group(topics, df["tag"]).round(4).reset_index(), f"bertopic_topic_share_by_category_{suffix}.csv")
    _save(pd.DataFrame({"review_id": df["review_id"], "bertopic_topic": topics}), "bertopic_assignments.csv")


def step_compare(args):
    nmf = pd.read_csv(config.RESULTS_DIR / "nmf_assignments.csv")
    bt = pd.read_csv(config.RESULTS_DIR / "bertopic_assignments.csv")
    merged = nmf.merge(bt, on="review_id")
    res = evaluate.pipeline_agreement(merged["nmf_topic"], merged["bertopic_topic"])
    print(f"NMI (NMF vs. BERTopic, ohne Ausreißer): {res['nmi']:.3f}  (n={res['n_compared']})")
    _save(res["crosstab"].reset_index(), "pipeline_crosstab.csv")
    (config.RESULTS_DIR / "pipeline_agreement.json").write_text(
        json.dumps({"nmi": res["nmi"], "n_compared": res["n_compared"]}, indent=2)
    )


STEPS = {"preprocess": step_preprocess, "nmf": step_nmf, "bertopic": step_bertopic, "compare": step_compare}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--sample", type=int, default=None, help="Stichprobengröße (nur für Testläufe)")
    parser.add_argument("--nmf-k", type=int, default=None, help="Themenanzahl NMF festlegen (sonst höchste c_v)")
    parser.add_argument("--nr-topics", type=int, default=None, help="BERTopic: Themen nach dem Clustering auf diese Zahl reduzieren")
    parser.add_argument("--min-cluster-size", type=int, default=None, help="min_cluster_size festlegen (sonst höchste c_v)")
    args = parser.parse_args()
    for name in (STEPS if args.step == "all" else [args.step]):
        print(f"\n=== {name} ===")
        STEPS[name](args)
