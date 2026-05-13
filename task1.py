# Task 1. Baseline Models (Part A): BM25-based IR Model - Baseline1
# Design two baseline models, Baseline1 and Baseline2, by extending the BM25-based
# information retrieval model and the Jelinek-Mercer (JM) smoothing language model,
# respectively. Both models must operate using the same inputs and produce outputs
# in a consistent format.
#
# Inputs:
#   - All topics provided in Topics.txt
#   - All datasets contained in Doc_Collection.zip
#
# Outputs:
#   - Ranked document lists from the databases are saved as text files for all
#     topics. For example, for topic R135:
#         Baseline 1 -> Baseline1_R135_Ranking.dat
#         Baseline 2 -> Baseline2_R135_Ranking.dat
#   - All output files must be saved in the folder ModelOutputs
#
# You are required to apply:
#   - Equation 1 for Baseline 1 (BM25-based model)
#   - Equation 2 for Baseline 2 (JM smoothing language model)
#
# For each topic i, use its title as a query Qi to compute the BM25 score
# (Baseline 1) and the JM-smoothed likelihood ranking score (Baseline 2) for
# every document D in the corresponding dataset Dataset_i.
#
# Equation 1 (BM25):
#     BM25(D, Q) = sum_{t in Q} log( 1 + (N - n_t + 0.5) / (n_t + 0.5) )
#                                * ((k1 + 1) * f_t / (K + f_t))
#                                * ((k2 + 1) * qf_t / (k2 + qf_t))
# where k1 = 1.2, k2 = 500, b = 0.75, K = k1 * ((1 - b) + b * dl / avdl),
# dl is document D's length and avdl is the average length of a document in
# the dataset Dataset_i. The parameter meanings:
#     N    : total number of documents in Dataset_i
#     n_t  : number of documents in Dataset_i that contain term t
#     f_t  : frequency of term t in document D
#     qf_t : frequency of term t in the query Q
#
# This module also defines the shared helpers used by task2 and task3:
# the Doc class, preprocess_text, docParser, queryParser, topicsParser,
# df and avg_len.

import os
import math
from nltk.stem import SnowballStemmer

# Porter2 stemmer - NLTK ships the Snowball/Porter2 algorithm. Functionally
# equivalent to the stemming.porter2.stem() used in Assignment 1.
_stemmer = SnowballStemmer("english")

def stem(word):
    return _stemmer.stem(word)

# === PARAMETERS ===========================================================
# All paths are local to this folder so the submission runs stand-alone.
STOPWORDS_FILE = "common-english-words.txt"
DATASET_ROOT   = "DataSets"          # Dataset101 ... Dataset150
QUERIES_FILE   = "Queries-1.txt"     # 50 topic definitions
OUTPUT_DIR     = "ModelOutputs"      # ranked .dat files saved here

# BM25 parameters as specified in the assignment brief.
BM25_K1 = 1.2
BM25_K2 = 500
BM25_B  = 0.75

# Step 1) Document Reading and Processing
# The function reads all files from the input folder. For each file, it extracts
# the document ID and terms, and represents each document as a Doc object.
# You are required to define a Doc class using a Bag-of-Words representation with
# the following specifications:
#   - The Doc class must include a document identifier attribute, docID, which
#     is assigned the value of the itemid attribute in the <newsitem ...> tag
#     of the XML file.
#   - Each Doc object should be initialized with three attributes:
#       o docID    : the document identifier
#       o terms    : an empty dictionary storing term-frequency pairs of the
#                    form {string term : int frequency}
#       o doc_size : attribute representing the document length
#   - Additional methods such as get_docID(), get_termList(), get_doc_size(),
#     set_doc_size() and add_term() are defined below.

class Doc:
    def __init__(self, docID, terms, doc_size):
        self.docID = docID         # document identifier
        self.terms = terms         # dictionary storing term-frequency pairs
        self.doc_size = doc_size   # document length

    def get_docID(self):
        # return the document identifier
        return self.docID

    def get_doc_size(self):
        # return the document length
        return self.doc_size

    def set_doc_size(self, doc_size):
        # set the document length
        self.doc_size = doc_size

    def get_termList(self):
        # return a sorted list of all (term, frequency) pairs occurring in the document
        return sorted(self.terms.items())

    def add_term(self, term):
        # add a new term or increment its frequency if the term already exists
        if term in self.terms:
            self.terms[term] += 1
        else:
            self.terms[term] = 1

# Step 2) Text pre-processing
# The parsing function must implement basic text pre-processing steps, including
# tokenization, stop-word removal, and stemming.
#
# Tokenization
#   - word: raw string of characters separated by whitespace, extracted from the
#     text after removing XML tags, numerical tokens, and basic punctuation.
#   - term: normalized version of a word obtained after lowercasing, applying
#     Porter2 stemming, and filtering out stop words and tokens of length <= 2.
#
# Stop-word Removal and Stemming
#   - Read the stop-word file and store the stop words in a list named
#     stop_wordList. When adding a term to a document, check whether it appears
#     in stop_wordList; if so, the term should be ignored.
#   - Apply Porter2 stemming to normalize terms.

def preprocess_text(text, stop_words):
    extracted_text = text

    # remove HTML entities to prevent artifact tokens like quot, amp, lt
    html_entities = ["&quot;", "&amp;", "&lt;", "&gt;", "&apos;"]
    for entity in html_entities:
        extracted_text = extracted_text.replace(entity, " ")
    # print(extracted_text)

    # remove all XML tags by scanning for matched < ... > pairs
    while "<" in extracted_text and ">" in extracted_text:
        start_idx = extracted_text.find("<")
        end_idx = extracted_text.find(">", start_idx)
        if end_idx != -1:
            target_tag = extracted_text[start_idx:end_idx+1]
            extracted_text = extracted_text.replace(target_tag, " ")
        else:
            break
    # print(extracted_text)

    # remove all punctuation
    punctuation_marks = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    for char in punctuation_marks:
        extracted_text = extracted_text.replace(char, " ")
    # print(extracted_text)

    # split the text block into list of words
    full_word_list = extracted_text.split()
    # print(full_word_list)

    # remove number from the word list by checking if any digit is in the word
    word_list = [word for word in full_word_list if not any(c.isdigit() for c in word)]
    # print(word_list)

    terms = []
    for word in word_list:
        word_lower = word.lower()
        # remove stop word by filtering matching unstemmed lowercased word
        if word_lower not in stop_words and len(word_lower) > 2:
            # apply stemming algorithm
            stemmed_word = stem(word_lower)
            terms.append(stemmed_word)
    # print(terms)

    return full_word_list, word_list, terms

# Step 3) Document parsing
# Read every .xml file in a dataset folder, extract the itemid attribute on the
# <newsitem ...> tag and the contents of the <text> block, and return a
# dictionary keyed by docID whose values are Doc objects.

def docParser(stop_words, folder):
    # This collection is implemented using a dictionary where the key is docID
    # and value is Doc object
    doc_collection = {}

    # read xml files in the folder
    files_names = os.listdir(folder)
    # print(files_names)

    xml_files_names = [file for file in files_names if file.endswith(".xml")]
    # print(xml_files_names)

    for xml_file_name in xml_files_names:
        # print(xml_file_name)

        with open(folder + "/" + xml_file_name, "r", encoding="utf-8") as xml_file:
            xml_file_content = xml_file.read()

        # get docid by searching for the content between itemid=" and "
        docid = xml_file_content.split('itemid="')[1].split('"')[0]
        # print(docid)

        # get text block by searching for the content between <text> and </text>
        if "<text>" in xml_file_content and "</text>" in xml_file_content:
            extracted_text = xml_file_content.split("<text>")[1].split("</text>")[0]
        else:
            extracted_text = xml_file_content
        # print(extracted_text)

        # call the preprocess function to get word list, and terms
        full_word_list, word_list, terms = preprocess_text(extracted_text, stop_words)
        # print(full_word_list)
        # print(word_list)
        # print(terms)

        # document length is total words before numeric removal
        doc_size = len(full_word_list)
        # print(doc_size)

        # create Doc object with an empty dictionary for terms
        doc = Doc(docid, {}, 0)
        doc.set_doc_size(doc_size)
        # print(doc)

        for term in terms:
            doc.add_term(term)

        # construct collection of Doc objects
        doc_collection[docid] = doc
        # print(docid, doc.get_termList())

    # returns the complete collection of Doc objects
    # print(doc_collection)
    return doc_collection

# Query parsing function
# Apply exactly the same text transformation and preprocessing steps as those
# used in document parsing, including tokenization, stop-word removal, and
# stemming. Returns a dictionary of term-frequency pairs.

def queryParser(query, stop_words):
    # call the preprocess function to get word list, and terms
    full_word_list, word_list, terms = preprocess_text(query, stop_words)
    # print(terms)

    query_terms = {}
    for term in terms:
        # add new term or increment frequency
        if term in query_terms:
            query_terms[term] += 1
        else:
            query_terms[term] = 1
    return query_terms

# Topics parsing function
# Read Queries-1.txt, locate every <Query> block, extract the topic number
# from the <num> Number: line and the title from the <title> line, then
# parse the title with queryParser. Per the brief, only the title is used
# as the query Q_i.

def topicsParser(filepath, stop_words):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    # print(content)

    topics = {}

    # split on the <Query> opening tag; first chunk before the first tag is empty
    query_blocks = content.split("<Query>")
    for block in query_blocks[1:]:
        # close at the matching </Query>
        block = block.split("</Query>")[0]
        # print(block)

        # extract the topic number, e.g. "<num> Number: R101"
        num_idx = block.find("<num>")
        if num_idx == -1:
            continue
        num_line = block[num_idx:].split("\n", 1)[0]
        topic_id = num_line.replace("<num>", "").replace("Number:", "").strip()
        # print(topic_id)

        # extract the title - text after <title> up to the next newline
        title_idx = block.find("<title>")
        if title_idx == -1:
            continue
        title_line = block[title_idx:].split("\n", 1)[0]
        title_text = title_line.replace("<title>", "").strip()
        # print(title_text)

        # parse the title with the same preprocessing as documents
        topics[topic_id] = queryParser(title_text, stop_words)

    # print(topics)
    return topics

# Collection statistics
# df(coll) returns a dictionary of term document frequencies in the form
# {term: n_t, ...} where n_t is the number of documents in the collection
# that contain term t.

def df(coll):
    df_dict = {}
    for docID, doc in coll.items():
        for term in doc.terms.keys():
            if term in df_dict:
                df_dict[term] += 1
            else:
                df_dict[term] = 1
    # print(df_dict)
    return df_dict

# avg_len(coll) returns the average document length avdl across all documents
# in the collection, used by BM25 length normalisation.

def avg_len(coll):
    totalDocLength = 0
    # sum of all document lengths
    for doc in coll.values():
        totalDocLength += doc.get_doc_size()
    # print(totalDocLength)

    # calculate average document length
    avg_length = totalDocLength / len(coll) if len(coll) > 0 else 0
    # print(avg_length)
    return avg_length

# BM25 scoring (Baseline1)
# bm25(coll, query_terms, df_dict) returns a {docID: bm25_score} dictionary
# for every document in the collection coll given a parsed query.
#   - query_terms : dict {term: qf} produced by queryParser / topicsParser
#   - df_dict     : dict {term: n_t} produced by df(coll)
# Uses the Lucene-form IDF log(1 + (N - n_t + 0.5) / (n_t + 0.5)) given in
# Equation 1 of the brief; this expression is non-negative for every term.

def bm25(coll, query_terms, df_dict):
    k1 = BM25_K1
    b  = BM25_B
    k2 = BM25_K2

    # total number of documents
    N = len(coll)
    # print(N)

    # calculate average document length
    L_avg = avg_len(coll)
    # print(L_avg)

    bm25_scores = {}

    for docID, doc in coll.items():
        score = 0.0
        L_d = doc.get_doc_size()
        K = k1 * ((1 - b) + b * (L_d / L_avg)) if L_avg > 0 else 0

        for term, qf_t in query_terms.items():
            if term not in doc.terms:
                continue
            f_t = doc.terms[term]
            n_t = df_dict.get(term, 0)

            # idf component - Lucene form, Equation 1 of the brief
            idf = math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))

            # tf component
            tf = ((k1 + 1) * f_t) / (K + f_t) if (K + f_t) > 0 else 0

            # query tf component
            qtf = ((k2 + 1) * qf_t) / (k2 + qf_t)
            # print(idf, tf, qtf)

            score += idf * tf * qtf

        bm25_scores[docID] = score

    # dictionary of bm25 scores
    # print(bm25_scores)
    return bm25_scores

# Output helpers
# save_ranking writes a ranked list to ModelOutputs/<model>_<topic>_Ranking.dat
# in the two-column format shown in the brief.

def save_ranking(ranked, topic_id, model_name, output_dir, score_label):
    # ensure the output directory exists
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    out_path = output_dir + "/" + model_name + "_" + topic_id + "_Ranking.dat"
    # print(out_path)

    with open(out_path, "w", encoding="utf-8") as f:
        # first line carries the topic id and the score label, matching the
        # example given in the assignment brief
        f.write("Query " + topic_id + " (Doc_ID  " + score_label + "):\n")
        for doc_id, score in ranked:
            f.write(doc_id + " " + str(score) + "\n")

# Main
# Run Baseline1 over all 50 datasets (Dataset101 ... Dataset150) and save the
# corresponding ranking files. Also print the top-10 documents for each
# dataset to stdout for the appendix of the final report.

def main():
    # load stop words from file
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words_string = f.read().strip()
        stop_words_list = stop_words_string.split(",")
    # print(stop_words_list)

    # parse all 50 topics (R101 - R150), title only
    topics = topicsParser(QUERIES_FILE, stop_words_list)
    # print(topics)

    # iterate Dataset101 ... Dataset150 in order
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

        # document frequencies
        df_dict = df(doc_collection)
        # print(df_dict)

        # bm25 scores for the query
        bm25_scores = bm25(doc_collection, topics[topic_id], df_dict)
        # print(bm25_scores)

        # sort descending by score, break ties by docID
        ranked = sorted(bm25_scores.items(), key=lambda x: (-x[1], x[0]))
        # print(ranked)

        # write the .dat file and print the top-10 appendix
        save_ranking(ranked, topic_id, "Baseline1", OUTPUT_DIR, "BM25_Score")

        # print top-10 documents in descending order
        print(topic_id + " (Doc_ID BM25_Score):")
        for doc_id, score in ranked[:10]:
            print(doc_id + " " + str(score))
        print()

if __name__ == "__main__":
    main()
