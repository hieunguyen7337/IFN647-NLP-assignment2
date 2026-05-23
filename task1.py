# IFN647 - Assignment 2 - Group 10
# Members:
#   - Nam Phong Le     (n12122882)
#   - Khang Vo         (n12043052)
#   - Nhu Hieu Nguyen  (n12194778)
#
# Task 1 (a) - Baseline1: BM25-based information retrieval model
#
# For each topic i, use its title as query Q_i to compute the BM25 score
# (Equation 1) for every document D in dataset Dataset_i, then save the
# ranking to ModelOutputs/Baseline1_R{i}_Ranking.dat.
#
#   BM25(D, Q) = sum_{t in Q} log10(1 + (N - n_t + 0.5)/(n_t + 0.5))
#                             * ((k1+1) * f_t) / (K + f_t)
#                             * ((k2+1) * qf_t) / (k2 + qf_t)
#
# where k1 = 1.2, k2 = 500, b = 0.75, K = k1*((1-b) + b*dl/avdl),
#       N    : total number of documents in Dataset_i
#       n_t  : number of documents in Dataset_i that contain term t
#       f_t  : frequency of term t in document D
#       qf_t : frequency of term t in the query Q
#       dl   : document length, avdl: average document length

import os
import math
from nltk.stem import SnowballStemmer

# Porter2 stemmer (same algorithm as stemming.porter2 used in Asm1).
_stemmer = SnowballStemmer("english")

def stem(word):
    return _stemmer.stem(word)


# File / folder names. The spec uses Topics.txt, Doc_Collection/,
# Relevant_Judgements/; local copies may carry the Asm1 names instead.
def _resolve_existing(*candidates):
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]

STOPWORDS_FILE = "common-english-words.txt"
QUERIES_FILE   = _resolve_existing("Topics.txt", "Queries-1.txt")
DATASET_ROOT   = _resolve_existing("Doc_Collection", "DataSets")
OUTPUT_DIR     = "ModelOutputs"

# BM25 parameters fixed by the brief.
BM25_K1 = 1.2
BM25_K2 = 500
BM25_B  = 0.75


# Doc class - bag-of-words representation of a single XML document.
#   docID    : itemid attribute from the <newsitem ...> tag
#   terms    : {term: frequency} for non-stop, stemmed terms in <text>
#   doc_size : document length (raw word count before numeric removal)
class Doc:
    def __init__(self, docID, terms, doc_size):
        self.docID = docID
        self.terms = terms
        self.doc_size = doc_size

    def get_docID(self):
        return self.docID

    def get_doc_size(self):
        return self.doc_size

    def set_doc_size(self, doc_size):
        self.doc_size = doc_size

    def get_termList(self):
        return sorted(self.terms.items())

    def add_term(self, term):
        if term in self.terms:
            self.terms[term] += 1
        else:
            self.terms[term] = 1


# Text pre-processing: strip HTML entities and XML tags, drop punctuation
# and numeric tokens, lowercase, remove stop-words / short tokens, Porter2
# stem. Returns the raw word list (for document length) and the stemmed
# terms.
def preprocess_text(text, stop_words):
    # remove common HTML entities so tokens like "quot" don't survive
    for entity in ["&quot;", "&amp;", "&lt;", "&gt;", "&apos;"]:
        text = text.replace(entity, " ")

    # strip XML tags
    while "<" in text and ">" in text:
        start = text.find("<")
        end   = text.find(">", start)
        if end == -1:
            break
        text = text.replace(text[start:end+1], " ")

    # drop punctuation
    for ch in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
        text = text.replace(ch, " ")

    full_word_list = text.split()
    # drop tokens containing digits
    word_list = [w for w in full_word_list if not any(c.isdigit() for c in w)]

    terms = []
    for w in word_list:
        w = w.lower()
        if w not in stop_words and len(w) > 2:
            terms.append(stem(w))

    return full_word_list, word_list, terms


# Document parsing: read every .xml file in folder, extract itemid + <text>,
# return {docID: Doc}.
def docParser(stop_words, folder):
    doc_collection = {}

    xml_files = [f for f in os.listdir(folder) if f.endswith(".xml")]
    for xml_file in xml_files:
        with open(folder + "/" + xml_file, "r", encoding="utf-8") as f:
            content = f.read()

        # itemid attribute on <newsitem ...>
        docid = content.split('itemid="')[1].split('"')[0]

        # <text> ... </text> block
        if "<text>" in content and "</text>" in content:
            text = content.split("<text>")[1].split("</text>")[0]
        else:
            text = content

        full_word_list, _, terms = preprocess_text(text, stop_words)

        doc = Doc(docid, {}, len(full_word_list))
        for t in terms:
            doc.add_term(t)
        doc_collection[docid] = doc

    return doc_collection


# Query parser - apply the same preprocessing as documents and return a
# {term: qf} bag of words.
def queryParser(query, stop_words):
    _, _, terms = preprocess_text(query, stop_words)
    qf = {}
    for t in terms:
        if t in qf:
            qf[t] += 1
        else:
            qf[t] = 1
    return qf


# Topics parser - read Topics.txt (or Queries-1.txt). The spec uses
# <Topic>...</Topic> blocks; Asm1 reuse data uses <Query>...</Query>. Both
# are handled. Only the <title> is used as the query (per the brief).
# Returns {topic_id: {"title": str, "terms": {term: qf}}}.
def topicsParser(filepath, stop_words):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    if "<Topic>" in content:
        open_tag, close_tag = "<Topic>", "</Topic>"
    else:
        open_tag, close_tag = "<Query>", "</Query>"

    topics = {}
    for block in content.split(open_tag)[1:]:
        block = block.split(close_tag)[0]

        # <num> Number: R101
        if "<num>" not in block or "<title>" not in block:
            continue
        num_line = block[block.find("<num>"):].split("\n", 1)[0]
        topic_id = num_line.replace("<num>", "").replace("Number:", "").strip()

        title_line = block[block.find("<title>"):].split("\n", 1)[0]
        title_text = title_line.replace("<title>", "").replace("</title>", "").strip()

        topics[topic_id] = {
            "title": title_text,
            "terms": queryParser(title_text, stop_words),
        }

    return topics


# Collection statistics
def df(coll):
    # df[t] = number of documents containing term t
    df_dict = {}
    for doc in coll.values():
        for t in doc.terms.keys():
            df_dict[t] = df_dict.get(t, 0) + 1
    return df_dict

def avg_len(coll):
    if len(coll) == 0:
        return 0
    return sum(d.get_doc_size() for d in coll.values()) / len(coll)


# BM25 - Equation 1 of the brief.
def bm25(coll, query_terms, df_dict):
    k1, k2, b = BM25_K1, BM25_K2, BM25_B
    N     = len(coll)
    L_avg = avg_len(coll)

    scores = {}
    for docID, doc in coll.items():
        L_d = doc.get_doc_size()
        K   = k1 * ((1 - b) + b * (L_d / L_avg)) if L_avg > 0 else 0

        score = 0.0
        for term, qf_t in query_terms.items():
            if term not in doc.terms:
                continue
            f_t = doc.terms[term]
            n_t = df_dict.get(term, 0)
            idf = math.log10(1 + (N - n_t + 0.5) / (n_t + 0.5))
            tf  = ((k1 + 1) * f_t) / (K + f_t) if (K + f_t) > 0 else 0
            qtf = ((k2 + 1) * qf_t) / (k2 + qf_t)
            score += idf * tf * qtf

        scores[docID] = score

    return scores


# Write a ranked list to ModelOutputs/<model>_<topic>_Ranking.dat using the
# header format shown in the brief.
def save_ranking(ranked, topic_id, model_name, output_dir, score_label, title=""):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    out_path = output_dir + "/" + model_name + "_" + topic_id + "_Ranking.dat"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write('Query is the topic title = "' + title + '"\n')
        f.write("\n")
        f.write("Doc_ID  " + score_label + "\n")
        for doc_id, score in ranked:
            f.write(doc_id + " " + str(score) + "\n")


def main():
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words = f.read().strip().split(",")

    topics = topicsParser(QUERIES_FILE, stop_words)

    # outer loop over all 50 datasets (R101..R150)
    for i in range(101, 151):
        topic_id = "R" + str(i)
        dataset_folder = DATASET_ROOT + "/Dataset" + str(i)

        if not os.path.isdir(dataset_folder) or topic_id not in topics:
            continue

        coll    = docParser(stop_words, dataset_folder)
        df_dict = df(coll)
        scores  = bm25(coll, topics[topic_id]["terms"], df_dict)

        # sort descending, break ties by docID
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

        save_ranking(ranked, topic_id, "Baseline1", OUTPUT_DIR,
                     "BM25_Score", title=topics[topic_id]["title"])

        # top-10 per dataset (printed to stdout for the appendix)
        print(topic_id + " (Doc_ID BM25_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()


if __name__ == "__main__":
    main()
