# IFN647 - Assignment 2 - Group 10
# Members:
#   - Nam Phong Le     (n12122882)
#   - Khang Vo         (n12043052)
#   - Nhu Hieu Nguyen  (n12194778)
#
# Task 1 (b) - Baseline2: Jelinek-Mercer smoothing language model
#
# For each topic i, use its title as query Q_i to compute the JM-smoothed
# query-likelihood score (Equation 2) for every document D in Dataset_i.
#
#   JM(D, Q) = sum_{q_j in Q} log10( (1 - lambda) * f_{qj,D}/|D|
#                                  + lambda      * c_qj / |Dataset_i| )
#
# where f_{qj,D} : occurrences of query word q_j in document D
#       |D|      : number of word occurrences in D
#       c_qj     : occurrences of q_j in the whole Dataset_i (collection freq)
#       |Dataset_i| : total number of word occurrences in Dataset_i
#       lambda   : smoothing weight, fixed at 0.3 by the brief
#       n        : number of query terms (j = 1..n)

import os
import math

from task1 import (
    docParser, topicsParser, save_ranking,
    STOPWORDS_FILE, QUERIES_FILE, DATASET_ROOT, OUTPUT_DIR,
)

LAMBDA = 0.3


# Collection frequency of each term: cf[t] = total occurrences in the
# dataset across all documents.
def collection_freq(coll):
    cf = {}
    for doc in coll.values():
        for t, f in doc.terms.items():
            cf[t] = cf.get(t, 0) + f
    return cf

# |Dataset_i| - total word occurrences across the dataset.
def collection_size(coll):
    return sum(d.get_doc_size() for d in coll.values())


# JM-smoothed query-likelihood (Equation 2). Returns {docID: log10 score}.
def jm_lm(coll, query_terms, lambda_=LAMBDA):
    cf       = collection_freq(coll)
    coll_len = collection_size(coll)

    scores = {}
    for docID, doc in coll.items():
        D_len = doc.get_doc_size()
        if D_len == 0 or coll_len == 0:
            scores[docID] = float("-inf")
            continue

        log_score = 0.0
        for term in query_terms.keys():
            f_qd = doc.terms.get(term, 0)
            c_q  = cf.get(term, 0)
            prob = (1 - lambda_) * (f_qd / D_len) + lambda_ * (c_q / coll_len)
            if prob > 0:
                log_score += math.log10(prob)
            else:
                # query term unseen in both doc and collection
                log_score = float("-inf")
                break

        scores[docID] = log_score

    return scores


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
        scores = jm_lm(coll, topics[topic_id]["terms"], LAMBDA)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

        save_ranking(ranked, topic_id, "Baseline2", OUTPUT_DIR,
                     "JM_Score", title=topics[topic_id]["title"])

        print(topic_id + " (Doc_ID JM_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()


if __name__ == "__main__":
    main()
