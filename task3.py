# Task 2. Custom Model - Model_C: JM Pseudo-Relevance Feedback + KL-Divergence Re-ranking
# Design your own ranking model, Model_C, leveraging knowledge from this unit,
# such as learning to rank and pseudo relevance techniques, to rank documents
# in each dataset. Model_C must operate using the same inputs and produce
# outputs in a consistent format as in Task 1.
#
# Lecture basis:
#   - Week 6, Slide 17 : Pseudo Relevance Feedback (PRF) definition - assume
#     top-k documents returned by an initial ranking are pseudo-relevant.
#   - Week 8, Slides 14-22 : Relevance Language Model + KL-Divergence re-ranking
#     (two-pass PRF using KL divergence between relevance model and doc model).
#
# Inputs:
#   - All topics provided in Topics.txt
#   - All datasets contained in Doc_Collection.zip
#
# Outputs:
#   - Ranked document lists from the databases are saved as text files for
#     all topics. For example, for topic R135:
#         Model_C -> ModelC_R135_Ranking.dat
#   - All output files must be saved in the folder ModelOutputs
#
# Algorithm (Two-Pass PRF with KL-Divergence Re-ranking)
#   Step 1) Parse the dataset into a Doc collection.
#   Step 2) Compute JM query-likelihood scores for all documents (Pass 1).
#   Step 3) Treat the top-K documents from Pass 1 as pseudo-relevant.
#   Step 4) Estimate a Relevance Language Model P(w|R) from the pseudo-relevant
#           documents by weighting each document's JM word probabilities by its
#           normalised query-likelihood score:
#               P(w|R) = sum_{d in top-K} P(w|d) * (P(Q|d) / Z)
#           where Z = sum of P(Q|d) for d in top-K (normalisation constant).
#   Step 5) Re-rank ALL documents by the negative KL-divergence between the
#           relevance model R and the document model D (Pass 2):
#               score_KL(D) = -KL(R||D) = sum_w P(w|R) * log10(P(w|D))
#   Step 6) Sort documents by score_KL descending.
#   Step 7) Save the resulting ranking to ModelC_R{i}_Ranking.dat.
#
# Differences from the two baselines
#   - Baseline1 ranks using BM25 in a single pass with the bare topic title.
#   - Baseline2 ranks using JM query-likelihood in a single pass with the
#     bare topic title.
#   - Model_C uses a TWO-PASS approach. Pass 1 (JM) identifies pseudo-relevant
#     documents. A Relevance Language Model P(w|R) is estimated from those
#     documents by averaging their JM word distributions, weighted by query
#     likelihood. Pass 2 re-ranks all documents by their similarity (negative
#     KL-divergence) to P(w|R). This exploits document-side evidence not
#     available to either single-pass baseline.
#
# Parameter TOP_K_DOCS is tuned by grid search in task4.py; the default
# below is the value that produced the highest MAP across all 50 datasets.

import os
import math

from task1 import (
    docParser,
    topicsParser,
    STOPWORDS_FILE,
    DATASET_ROOT,
    QUERIES_FILE,
    OUTPUT_DIR,
    save_ranking,
)
from task2 import jm_lm, collection_freq, collection_size, LAMBDA

# === PARAMETERS ===========================================================
# TOP_K_DOCS: number of top-ranked Pass-1 documents treated as pseudo-relevant
# for estimating the Relevance Language Model P(w|R).
# Larger K may include noisy non-relevant documents; smaller K may miss
# relevant information. Tuned by grid search in task4.py.
TOP_K_DOCS = 15

# _normalize_log_scores
# Convert a dict of log10-base scores {docID: log10_score} to a probability
# distribution, using log-sum-exp for numerical stability.
# Documents with score -inf receive weight 0.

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

# estimate_relevance_model
# Build P(w|R) from the top-K pseudo-relevant documents.
# Each document d contributes its JM word distribution P(w|d), weighted by
# its normalised query-likelihood P(Q|d)/Z.
#
#   P(w|R) = sum_{d in top-K}  P(w|d) * (P(Q|d) / Z)
#
# Returns a dict {term: probability} covering all terms in the top-K docs.
# Only terms with P(w|R) above VOCAB_THRESHOLD are kept to avoid iterating
# over the full vocabulary for every document in the re-ranking step.

VOCAB_THRESHOLD = 1e-7

def estimate_relevance_model(coll, top_k_ranked, cf, coll_len, lambda_=LAMBDA):
    # top_k_ranked: list of (docID, ql_score) for the top-K docs from Pass 1
    ql_dict = dict(top_k_ranked)
    weights = _normalize_log_scores(ql_dict)

    P_w_R = {}
    for doc_id, weight in weights.items():
        if weight == 0.0:
            continue
        doc = coll[doc_id]
        D_len = doc.get_doc_size()
        if D_len == 0:
            continue
        for term, freq in doc.terms.items():
            # P(w|d) via JM smoothing (same formula as Baseline2)
            c_w = cf.get(term, 0)
            P_w_d = (1 - lambda_) * (freq / D_len) + lambda_ * (c_w / coll_len)
            P_w_R[term] = P_w_R.get(term, 0.0) + weight * P_w_d

    # prune very low-weight terms for efficiency
    return {w: p for w, p in P_w_R.items() if p > VOCAB_THRESHOLD}

# kl_divergence_score
# Compute -KL(R || D) for a single document D given the relevance model P_w_R.
#
#   score_KL(D) = sum_{w: P(w|R)>0}  P(w|R) * log10( P(w|D) )
#
# P(w|D) is the JM-smoothed word probability. If P(w|D) = 0 for any term
# with P(w|R) > 0, the document receives -inf.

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
            # term absent from both document and collection
            score += p_w_r * math.log10(lambda_ * (c_w / coll_len + 1e-15))
    return score

# model_c
# Two-pass PRF pipeline for a single (collection, query) pair.
# Returns a {docID: kl_score} dictionary for the final re-ranked results.

def model_c(coll, query_terms, k=TOP_K_DOCS):
    cf       = collection_freq(coll)
    coll_len = collection_size(coll)

    # Pass 1: JM query-likelihood ranking
    jm_scores   = jm_lm(coll, query_terms)
    jm_ranked   = sorted(jm_scores.items(), key=lambda x: (-x[1], x[0]))

    # Pass 2 setup: estimate relevance model from top-K pseudo-relevant docs
    top_k       = jm_ranked[:k]
    P_w_R       = estimate_relevance_model(coll, top_k, cf, coll_len)

    # Pass 2: re-rank all documents by negative KL-divergence
    kl_scores = {}
    for docID, doc in coll.items():
        kl_scores[docID] = kl_divergence_score(doc, P_w_R, cf, coll_len)

    return kl_scores

# Main
# Run Model_C over all 50 datasets and save the corresponding ranking files.

def main():
    # load stop words from file
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words_string = f.read().strip()
        stop_words_list = stop_words_string.split(",")

    # parse all 50 topics (R101 - R150), title only (same as baselines)
    topics = topicsParser(QUERIES_FILE, stop_words_list)

    for i in range(101, 151):
        topic_id = "R" + str(i)
        dataset_folder = DATASET_ROOT + "/Dataset" + str(i)

        if not os.path.isdir(dataset_folder):
            print("[skip] " + dataset_folder + " not found")
            continue
        if topic_id not in topics:
            print("[skip] no topic found for " + topic_id)
            continue

        # parse documents
        doc_collection = docParser(stop_words_list, dataset_folder)

        # Model_C: two-pass PRF + KL-divergence re-ranking
        scores = model_c(doc_collection, topics[topic_id], TOP_K_DOCS)

        # sort descending by score, break ties by docID
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

        # write .dat file and print top-10
        save_ranking(ranked, topic_id, "ModelC", OUTPUT_DIR, "ModelC_Score")

        print(topic_id + " (Doc_ID ModelC_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()

if __name__ == "__main__":
    main()
