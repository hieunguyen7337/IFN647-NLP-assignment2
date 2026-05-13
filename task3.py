# Task 2. Custom Model - Model_C: BM25 with Pseudo-Relevance Feedback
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
# Algorithm
#   Step 1) Parse the dataset into a Doc collection.
#   Step 2) Compute df and an initial BM25 ranking using only the topic title.
#   Step 3) Treat the top-K documents from that initial ranking as pseudo-
#           relevant feedback.
#   Step 4) Pool the terms of those K documents weighted by their in-document
#           frequency, remove terms already in the query, and pick the top-M.
#   Step 5) Build an expanded query containing the original title terms with
#           their original qf plus the M feedback terms each with qf=1.
#   Step 6) Re-rank every document with BM25 against the expanded query.
#   Step 7) Save the resulting ranking to ModelC_R{i}_Ranking.dat.
#
# Differences from the two baselines
#   - Baseline1 ranks once with the bare topic title using BM25.
#   - Baseline2 ranks once with the bare topic title using a JM-smoothed
#     query-likelihood language model.
#   - Model_C runs BM25 twice and uses the first-pass top-K results as a
#     proxy for relevance judgements, exploiting document-side evidence
#     that is not visible to either baseline.
#
# Parameters TOP_K_DOCS and TOP_M_TERMS are tuned by the grid search in
# task4.py; the defaults below are the (k, m) combination that produced
# the highest MAP across all 50 datasets.

import os

from task1 import (
    docParser,
    topicsParser,
    df,
    bm25,
    STOPWORDS_FILE,
    DATASET_ROOT,
    QUERIES_FILE,
    OUTPUT_DIR,
    save_ranking,
)

# === PARAMETERS ===========================================================
# Defaults below are the (k, m) combination that maximised MAP across all
# 50 datasets in the grid search performed by task4.py. The grid search
# log is preserved at ModelC_GridSearch.csv.
TOP_K_DOCS  = 5    # number of top-ranked docs treated as pseudo-relevant
TOP_M_TERMS = 5    # number of expansion terms appended to the query

# select_expansion_terms
# Pool the term frequencies of the top-K docs, remove terms already in the
# query, and return the top-M terms (by accumulated frequency) as a list.

def select_expansion_terms(coll, ranked, query_terms, k, m):
    expansion_counts = {}
    for doc_id, _ in ranked[:k]:
        if doc_id not in coll:
            continue
        for term, freq in coll[doc_id].terms.items():
            if term in query_terms:
                continue
            if term in expansion_counts:
                expansion_counts[term] += freq
            else:
                expansion_counts[term] = freq
    # print(expansion_counts)

    # sort by accumulated frequency desc, break ties by term for stable output
    sorted_terms = sorted(expansion_counts.items(), key=lambda x: (-x[1], x[0]))
    # print(sorted_terms[:m])
    return [term for term, _ in sorted_terms[:m]]

# expand_query
# Merge the original parsed query with the M feedback terms. Original qf
# values are preserved; newly added expansion terms get qf=1 by default.

def expand_query(query_terms, expansion_terms):
    expanded = dict(query_terms)
    for term in expansion_terms:
        if term in expanded:
            expanded[term] += 1
        else:
            expanded[term] = 1
    # print(expanded)
    return expanded

# model_c
# Full PRF pipeline for a single (collection, query) pair. Returns the
# final {docID: score} dictionary produced by the second-pass BM25 ranking.

def model_c(coll, query_terms, k=TOP_K_DOCS, m=TOP_M_TERMS):
    df_dict = df(coll)
    # print(df_dict)

    # Step 2) first-pass BM25 ranking with the bare title query
    initial_scores = bm25(coll, query_terms, df_dict)
    initial_ranked = sorted(initial_scores.items(), key=lambda x: (-x[1], x[0]))
    # print(initial_ranked[:k])

    # Step 4-5) build expanded query from the pseudo-relevant docs
    expansion_terms = select_expansion_terms(coll, initial_ranked, query_terms, k, m)
    expanded_query  = expand_query(query_terms, expansion_terms)
    # print(expanded_query)

    # Step 6) second-pass BM25 ranking with the expanded query
    return bm25(coll, expanded_query, df_dict)

# Main
# Run Model_C over all 50 datasets and save the corresponding ranking files.

def main():
    # load stop words from file
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words_string = f.read().strip()
        stop_words_list = stop_words_string.split(",")
    # print(stop_words_list)

    # parse all 50 topics (R101 - R150), title only
    topics = topicsParser(QUERIES_FILE, stop_words_list)
    # print(topics)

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
        # print(doc_collection)

        # Model_C scores with pseudo-relevance feedback
        scores = model_c(doc_collection, topics[topic_id], TOP_K_DOCS, TOP_M_TERMS)
        # print(scores)

        # sort descending by score, break ties by docID
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        # print(ranked)

        # write the .dat file and print the top-10 appendix
        save_ranking(ranked, topic_id, "ModelC", OUTPUT_DIR, "ModelC_Score")

        # print top-10 documents in descending order
        print(topic_id + " (Doc_ID ModelC_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()

if __name__ == "__main__":
    main()
