# Evaluation: c_v-Kohärenz, Rezensionsanteile, Stichproben, Vergleich beider Pipelines
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.metrics import normalized_mutual_info_score

import config


def _unigrams(terms, dictionary, topn):
    # Bigramme in Einzelwörter zerlegen (c_v rechnet auf Tokenebene)
    out = []
    for term in terms:
        for word in term.split():
            if word in dictionary.token2id and word not in out:
                out.append(word)
    return out[:topn]


def coherence_cv(topic_terms, tokenized_texts, topn: int = config.TOP_N_TERMS) -> float:
    dictionary = Dictionary(tokenized_texts)
    topics = [_unigrams(t, dictionary, topn) for t in topic_terms]
    topics = [t for t in topics if len(t) >= 2]
    if not topics:
        return float("nan")
    model = CoherenceModel(
        topics=topics, texts=tokenized_texts, dictionary=dictionary,
        coherence="c_v", processes=1,
    )
    return float(model.get_coherence())


def topic_table(assignments, topic_terms, topic_ids=None) -> pd.DataFrame:
    # Rezensionsanteil je Thema (BERTopic: Thema -1 = Ausreißer)
    counts = pd.Series(assignments).value_counts().sort_index()
    total = int(counts.sum())
    ids = topic_ids if topic_ids is not None else list(range(len(topic_terms)))
    rows = []
    for tid, terms in zip(ids, topic_terms):
        n = int(counts.get(tid, 0))
        rows.append({"topic": tid, "n_reviews": n, "share": n / total, "top_terms": ", ".join(terms)})
    if -1 in counts.index and -1 not in ids:
        rows.append({"topic": -1, "n_reviews": int(counts[-1]), "share": counts[-1] / total, "top_terms": "(Ausreißer)"})
    return pd.DataFrame(rows).sort_values("n_reviews", ascending=False).reset_index(drop=True)


def sample_reviews(df, assignments, scores=None, n: int = config.N_SAMPLES_PER_TOPIC) -> pd.DataFrame:
    """n Rezensionen je Thema für die manuelle Stichprobe.

    Mit ``scores`` (NMF): die Hälfte mit den höchsten Themengewichten (typische Beispiele, meist kurz),
    der Rest zufällig (fester Seed), damit die Prüfung nicht nur kurze Texte sieht.
    Ohne ``scores`` (BERTopic): zufällige Auswahl.
    """
    tmp = df[["review_id", "tag", "appName", "text_light"]].copy()
    tmp["topic"] = assignments
    shuffled = tmp.sample(frac=1, random_state=config.SEED)
    if scores is None:
        picked = shuffled.groupby("topic").head(n)
    else:
        tmp["score_w"] = scores
        n_top = (n + 1) // 2
        top = tmp.sort_values("score_w", ascending=False).groupby("topic").head(n_top)
        rest = shuffled[~shuffled["review_id"].isin(top["review_id"])].groupby("topic").head(n - n_top)
        picked = pd.concat([top.drop(columns="score_w"), rest])
    return picked.sort_values("topic").reset_index(drop=True)


def share_by_group(assignments, groups) -> pd.DataFrame:
    # Anteil jedes Themas innerhalb einer Gruppe (z. B. App oder Kategorie)
    return pd.crosstab(pd.Series(groups, name="group"), pd.Series(assignments, name="topic"), normalize="index")


def pipeline_agreement(nmf_assignments, bertopic_assignments) -> dict:
    # Übereinstimmung beider Pipelines (ohne BERTopic-Ausreißer): NMI und Kreuztabelle
    a = pd.Series(nmf_assignments)
    b = pd.Series(bertopic_assignments)
    mask = b != -1
    return {
        "nmi": float(normalized_mutual_info_score(a[mask], b[mask])),
        "n_compared": int(mask.sum()),
        "crosstab": pd.crosstab(a[mask].rename("nmf_topic"), b[mask].rename("bertopic_topic")),
    }
