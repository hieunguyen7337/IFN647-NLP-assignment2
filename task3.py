# IFN647 - Assignment 2 - Group 10
# Members:
#   - Nam Phong Le     (n12122882)
#   - Khang Vo         (n12043052)
#   - Nhu Hieu Nguyen  (n12194778)
#
# Task 2 - Model_C: JM Pseudo-Relevance Feedback + KL-Divergence Re-ranking
#
# Two-pass ranking that leverages pseudo relevance feedback (Week 6, slide 17)
# and the relevance language model / KL-divergence re-ranking framework
# (Week 8, slides 14-22).
#
#   Step 1: parse the dataset into a Doc collection.
#   Step 2: Pass 1 - JM query-likelihood ranking (same as Baseline2).
#   Step 3: take the top-K documents from Pass 1 as pseudo-relevant.
#   Step 4: estimate the relevance language model
#               P(w|R) = sum_{d in top-K}  P(w|d) * P(Q|d) / Z
#           where P(w|d) is the JM-smoothed unigram distribution and Z is
#           the sum of the (un-normalised) likelihoods over the top-K docs.
#   Step 5: Pass 2 - re-rank ALL documents by the negative KL-divergence
#               score(D) = -KL(R || D) = sum_w P(w|R) * log10 P(w|D)
#   Step 6: sort descending, save to ModelOutputs/ModelC_R{i}_Ranking.dat.
#
# Differences from the two baselines:
#   - Baseline1 (BM25) and Baseline2 (JM) are single-pass and use only the
#     bare topic title.
#   - Model_C is two-pass: it harvests document-side evidence from the top-K
#     Pass-1 documents and re-ranks via KL-divergence against a smoothed
#     relevance model, so terms that frequently co-occur with the query in
#     likely-relevant documents pull related documents up the ranking.

import os
import math

from task1 import (
    docParser, topicsParser, save_ranking,
    STOPWORDS_FILE, QUERIES_FILE, DATASET_ROOT, OUTPUT_DIR,
)
from task2 import jm_lm, collection_freq, collection_size, LAMBDA

# Number of top-ranked Pass-1 documents treated as pseudo-relevant. Tuned
# by grid search in task4.py.
TOP_K_DOCS = 15

# Drop relevance-model terms below this probability to keep Pass 2 cheap.
VOCAB_THRESHOLD = 1e-7


# Convert {docID: log10_score} into a probability distribution that sums
# to 1, using max-stabilised exponentiation (log-sum-exp in base 10).
def _normalize_log_scores(log_scores):
    finite = {d: s for d, s in log_scores.items() if s != float("-inf")}
    if not finite:
        return {d: 0.0 for d in log_scores}
    max_s = max(finite.values())
    exp_s = {d: 10 ** (s - max_s) for d, s in finite.items()}
    Z = sum(exp_s.values())
    weights = {d: v / Z for d, v in exp_s.items()}
    for d in log_scores:
        if d not in weights:
            weights[d] = 0.0
    return weights


# Estimate the relevance language model P(w|R) from the top-K pseudo-
# relevant documents (Step 4).
def estimate_relevance_model(coll, top_k_ranked, cf, coll_len, lambda_=LAMBDA):
    weights = _normalize_log_scores(dict(top_k_ranked))

    P_w_R = {}
    for doc_id, weight in weights.items():
        if weight == 0.0:
            continue
        doc = coll[doc_id]
        D_len = doc.get_doc_size()
        if D_len == 0:
            continue
        for term, freq in doc.terms.items():
            c_w   = cf.get(term, 0)
            P_w_d = (1 - lambda_) * (freq / D_len) + lambda_ * (c_w / coll_len)
            P_w_R[term] = P_w_R.get(term, 0.0) + weight * P_w_d

    return {w: p for w, p in P_w_R.items() if p > VOCAB_THRESHOLD}


# -KL(R || D) for a single document; the JM smoothing ensures log10(P_w_d)
# is always defined.
def kl_divergence_score(doc, P_w_R, cf, coll_len, lambda_=LAMBDA):
    D_len = doc.get_doc_size()
    if D_len == 0:
        return float("-inf")

    score = 0.0
    for term, p_w_r in P_w_R.items():
        freq  = doc.terms.get(term, 0)
        c_w   = cf.get(term, 0)
        P_w_d = (1 - lambda_) * (freq / D_len) + lambda_ * (c_w / coll_len)
        if P_w_d > 0:
            score += p_w_r * math.log10(P_w_d)
        else:
            score += p_w_r * math.log10(lambda_ * (c_w / coll_len + 1e-15))
    return score


# Two-pass pipeline for a single (collection, query) pair.
def model_c(coll, query_terms, k=TOP_K_DOCS):
    cf       = collection_freq(coll)
    coll_len = collection_size(coll)

    # Pass 1: JM query-likelihood
    jm_scores = jm_lm(coll, query_terms)
    jm_ranked = sorted(jm_scores.items(), key=lambda x: (-x[1], x[0]))

    # Pass 2: relevance model + KL re-ranking
    top_k = jm_ranked[:k]
    P_w_R = estimate_relevance_model(coll, top_k, cf, coll_len)

    kl_scores = {}
    for docID, doc in coll.items():
        kl_scores[docID] = kl_divergence_score(doc, P_w_R, cf, coll_len)

    return kl_scores


def main():
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words = f.read().strip().split(",")

    topics = topicsParser(QUERIES_FILE, stop_words)

    for i in range(101, 151):
        topic_id = "R" + str(i)
        dataset_folder = DATASET_ROOT + "/Dataset" + str(i)

        if not os.path.isdir(dataset_folder) or topic_id not in topics:
            continue

        coll   = docParser(stop_words, dataset_folder)
        scores = model_c(coll, topics[topic_id]["terms"], TOP_K_DOCS)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

        save_ranking(ranked, topic_id, "ModelC", OUTPUT_DIR,
                     "ModelC_Score", title=topics[topic_id]["title"])

        print(topic_id + " (Doc_ID ModelC_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()


if __name__ == "__main__":
    main()
