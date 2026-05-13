# Task 1. Baseline Models (Part B): Jelinek-Mercer Language Model - Baseline2
# The second baseline implements the JM-smoothed query-likelihood language
# model defined by Equation 2 of the assignment brief.
#
# Equation 2 (JM Language Model):
#     JM(D, Q) = sum_{q_j in Q} log( (1 - lambda) * f_{qj,D} / |D|
#                                  + lambda       * c_qj   / |Dataset_i| )
#
# where:
#     f_{qj,D}    : number of times query word q_j occurs in document D
#     |D|         : number of word occurrences in D (raw document length)
#     c_qj        : total occurrences of q_j across all documents in Dataset_i
#     |Dataset_i| : total number of word occurrences in dataset Dataset_i
#     lambda      : smoothing parameter, fixed at 0.3 by the brief
#
# This module reuses the Doc class and shared helpers defined in task1.py
# so that the document and query representations are identical between
# Baseline1 and Baseline2.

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

# === PARAMETERS ===========================================================
# Jelinek-Mercer smoothing weight, fixed by the assignment brief.
LAMBDA = 0.3

# Collection statistics needed for JM smoothing
# c_qj is the total in-collection frequency of each term; |Dataset_i| is the
# total number of term occurrences across the dataset (sum of doc_size).

def collection_freq(coll):
    cf = {}
    for doc in coll.values():
        for term, freq in doc.terms.items():
            if term in cf:
                cf[term] += freq
            else:
                cf[term] = freq
    # print(cf)
    return cf

def collection_size(coll):
    total = 0
    for doc in coll.values():
        total += doc.get_doc_size()
    # print(total)
    return total

# JM-smoothed query-likelihood score
# jm_lm(coll, query_terms, lambda_) returns a {docID: jm_log_score} dictionary
# applying Equation 2 to every document in the collection.

def jm_lm(coll, query_terms, lambda_=LAMBDA):
    cf       = collection_freq(coll)
    coll_len = collection_size(coll)

    jm_scores = {}
    for docID, doc in coll.items():
        log_score = 0.0
        D_len = doc.get_doc_size()
        if D_len == 0 or coll_len == 0:
            jm_scores[docID] = float("-inf")
            continue

        for term in query_terms.keys():
            f_qd = doc.terms.get(term, 0)
            c_q  = cf.get(term, 0)
            # smoothed probability mixes per-document MLE with collection MLE
            prob = (1 - lambda_) * (f_qd / D_len) + lambda_ * (c_q / coll_len)
            # print(term, f_qd, c_q, prob)
            if prob > 0:
                log_score += math.log(prob)
            else:
                # term unseen in both doc and collection - log-likelihood collapses
                log_score = float("-inf")
                break

        jm_scores[docID] = log_score

    # print(jm_scores)
    return jm_scores

# Main
# Run Baseline2 over all 50 datasets and save the corresponding ranking
# files, plus print the top-10 documents per dataset for the appendix.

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

        # jm scores for the query
        jm_scores = jm_lm(doc_collection, topics[topic_id], LAMBDA)
        # print(jm_scores)

        # rank descending by log-likelihood, break ties by docID
        ranked = sorted(jm_scores.items(), key=lambda x: (-x[1], x[0]))
        # print(ranked)

        # write the .dat file and print the top-10 appendix
        save_ranking(ranked, topic_id, "Baseline2", OUTPUT_DIR, "JM_Score")

        # print top-10 documents in descending order
        print(topic_id + " (Doc_ID JM_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()

if __name__ == "__main__":
    main()
