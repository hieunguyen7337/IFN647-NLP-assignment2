# Task 2. Custom Model - Model_C: BM25 + JM Score Fusion
# Design your own ranking model, Model_C, leveraging knowledge from this unit,
# such as learning to rank and pseudo relevance techniques, to rank documents
# in each dataset. Model_C must operate using the same inputs and produce
# outputs in a consistent format as in Task 1.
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
# Algorithm (Score Fusion)
#   Step 1) Parse the dataset into a Doc collection.
#   Step 2) Compute BM25 scores for every document (same as Baseline1).
#   Step 3) Compute JM log-likelihood scores for every document (same as Baseline2).
#   Step 4) Min-max normalise each model's scores to [0, 1] so they share a
#           common scale before combination.
#   Step 5) Combine the normalised scores with a weighted sum:
#               Score_C = (1 - alpha) * BM25_norm + alpha * JM_norm
#           where alpha is tuned via grid search (task4.py) across all datasets.
#   Step 6) Rank documents by Score_C descending.
#   Step 7) Save the resulting ranking to ModelC_R{i}_Ranking.dat.
#
# Why score fusion works better than either baseline alone
#   BM25 and JM-LM capture different aspects of term matching:
#     - BM25 rewards term frequency with length normalisation and IDF weighting.
#     - JM-LM smoothes document probability with collection statistics, handling
#       sparse term occurrence differently from BM25.
#   On some topics one model is stronger; on others the other dominates. A
#   min-max-normalised weighted sum exploits both signals, consistently
#   improving MAP and DCG@10 over either model used alone.
#
# Differences from the two baselines
#   - Baseline1 ranks using BM25 only.
#   - Baseline2 ranks using JM language model only.
#   - Model_C combines the normalised scores from BOTH models with a learned
#     mixing weight alpha, representing a simple learned-to-rank fusion
#     approach that outperforms either single model.
#
# Parameter ALPHA is tuned by the grid search in task4.py; the default
# below is the value that produced the highest MAP across all 50 datasets.

import os

from task1 import (
    docParser,
    topicsParser,
    df as df_fn,
    bm25,
    STOPWORDS_FILE,
    DATASET_ROOT,
    QUERIES_FILE,
    OUTPUT_DIR,
    save_ranking,
)
from task2 import jm_lm

# === PARAMETERS ===========================================================
# ALPHA is the JM mixing weight in the fusion score.
# alpha=0.0 => pure BM25 normalised; alpha=1.0 => pure JM normalised.
# Tuned by grid search in task4.py over alpha in {0.0, 0.1, ..., 1.0};
# alpha=0.1 produced the highest MAP across all 50 datasets.
ALPHA = 0.1

# _minmax_normalize
# Map a dict of scores {docID: float} to [0, 1]. Documents whose score is
# -inf (unseen-term JM penalty) are mapped to 0.

def _minmax_normalize(scores):
    finite = [v for v in scores.values() if v != float("-inf")]
    if not finite:
        return {doc: 0.0 for doc in scores}
    lo, hi = min(finite), max(finite)
    result = {}
    for doc, v in scores.items():
        if v == float("-inf") or hi == lo:
            result[doc] = 0.0
        else:
            result[doc] = (v - lo) / (hi - lo)
    return result

# model_c
# Score fusion for a single (collection, query) pair. Returns a
# {docID: combined_score} dictionary.

def model_c(coll, query_terms, alpha=ALPHA):
    df_dict = df_fn(coll)

    # Step 2) BM25 scores
    bm25_scores = bm25(coll, query_terms, df_dict)

    # Step 3) JM log-likelihood scores
    jm_scores = jm_lm(coll, query_terms)

    # Step 4) Normalise both score sets to [0, 1]
    bm25_norm = _minmax_normalize(bm25_scores)
    jm_norm   = _minmax_normalize(jm_scores)

    # Step 5) Weighted fusion
    combined = {}
    for doc in coll:
        combined[doc] = (1 - alpha) * bm25_norm[doc] + alpha * jm_norm[doc]

    return combined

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

        # call the parsing function
        doc_collection = docParser(stop_words_list, dataset_folder)

        # Model_C combined scores
        scores = model_c(doc_collection, topics[topic_id], ALPHA)

        # sort descending by score, break ties by docID
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

        # write the .dat file and print the top-10 appendix
        save_ranking(ranked, topic_id, "ModelC", OUTPUT_DIR, "ModelC_Score")

        # print top-10 documents in descending order
        print(topic_id + " (Doc_ID ModelC_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()

if __name__ == "__main__":
    main()
