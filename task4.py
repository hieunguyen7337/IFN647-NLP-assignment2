# Task 4. Evaluation and Validation
# Evaluate all three models using three standard effectiveness measures to
# provide a comprehensive comparison of ranking performance. Clearly report
# and analyse the results for each model across all datasets. In addition,
# describe the validation strategy used to tune the parameters of Model_C.
#
# In this task, you are required to use the provided relevance judgments
# (Relevant_Judgements.zip) to evaluate the ranking outputs of three models
# located in the ModelOutputs folder. Specifically, apply the following
# three effectiveness measures to assess the document ranking performance
# based on the saved outputs.
#   - Average Precision (AP) and Mean Average Precision (MAP)
#   - Precision at rank position 10 (precision@10) and the average
#   - Discounted Cumulative Gain at rank position 10 (DCG10) and the average
#
# DCG_p is computed with the binary-relevance formulation given in the brief:
#     DCG_p = rel_1 + sum_{i=2..p} ( rel_i / log_2(i) )
# where rel_i = 1 if the document at position i is relevant and 0 otherwise.
#
# Outputs:
#     Table1_AveragePrecision.csv
#     Table2_PrecisionAt10.csv
#     Table3_DCG10.csv
#     MAP_BarChart.png
#     P10_BarChart.png
#     DCG10_BarChart.png
#     ModelC_GridSearch.csv   - parameter validation log for Task 4(b)
#
# (b) Parameters used in Model_C
#     - TOP_K_DOCS  : number of top-ranked initial-pass documents treated as
#                     pseudo-relevant. Larger K brings in noisier feedback;
#                     smaller K may be too narrow.
#     - TOP_M_TERMS : number of expansion terms appended to the query.
#                     Larger M drifts further from the title; smaller M stays
#                     closer to the original query intent.
# Validation strategy: grid search over (TOP_K_DOCS, TOP_M_TERMS) measured
# by MAP across all 50 datasets. The full grid is written to
# ModelC_GridSearch.csv; the (k, m) row with the highest MAP justifies the
# defaults in task3.py.

import os
import math

import pandas as pd
import matplotlib.pyplot as plt

from task1 import (
    docParser,
    topicsParser,
    STOPWORDS_FILE,
    DATASET_ROOT,
    QUERIES_FILE,
    OUTPUT_DIR,
    bm25,
    df as df_fn,
)
from task2 import jm_lm
from task3 import model_c

# === PARAMETERS ===========================================================
JUDGE_ROOT  = "EvaluationBenchmark"   # relevance judgement files Dataset{i}.txt
RESULTS_DIR = "."                     # tables, charts and grid log land here

CUTOFF = 10   # P@10 and DCG@10 per the brief

# Relevance judgement loader
# File format per the brief: one line per (topic doc rel) triple, separated
# by whitespace. The rel value is 0 (non-relevant) or 1 (relevant).

def load_relevance(path):
    relmap = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            # parts = [topic_id, doc_id, rel]
            relmap[parts[1]] = int(parts[2])
    # print(relmap)
    return relmap

# Ranking loader
# Reads a saved .dat file and returns the ordered list of doc IDs. The
# score column is ignored - the file is already sorted by descending score.

def load_ranking(path):
    ranked = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            # skip the header "Query Rxxx (Doc_ID ...):" line written by save_ranking
            if idx == 0 and line.startswith("Query"):
                continue
            parts = line.strip().split()
            if len(parts) < 1:
                continue
            ranked.append(parts[0])
    # print(ranked[:10])
    return ranked

# Effectiveness measures

def average_precision(ranked, relmap):
    # AP = (sum over relevant ranks of precision@rank) / total relevant
    total_relevant = sum(1 for r in relmap.values() if r == 1)
    if total_relevant == 0:
        return 0.0

    hits = 0
    sum_prec = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if relmap.get(doc_id, 0) == 1:
            hits += 1
            sum_prec += hits / rank
    # print(sum_prec, total_relevant)
    return sum_prec / total_relevant

def precision_at_k(ranked, relmap, k=CUTOFF):
    top_k = ranked[:k]
    hits = sum(1 for d in top_k if relmap.get(d, 0) == 1)
    # print(hits, k)
    return hits / k

def dcg_at_k(ranked, relmap, k=CUTOFF):
    # binary relevance, brief formula: rel_1 + sum_{i=2..k} rel_i / log2(i)
    if not ranked:
        return 0.0
    score = float(relmap.get(ranked[0], 0))
    for i in range(2, k + 1):
        if i - 1 >= len(ranked):
            break
        rel = relmap.get(ranked[i - 1], 0)
        if rel != 0:
            score += rel / math.log2(i)
    # print(score)
    return score

# Helper: build the path to a saved ranking .dat file.

def ranking_path(model_name, topic_id):
    return OUTPUT_DIR + "/" + model_name + "_" + topic_id + "_Ranking.dat"

# gather_rankings
# Build per-topic ranking lists for all three models. If saved .dat files
# are present they are loaded directly; otherwise the model is run inline
# so task4 can produce evaluation tables even before task1/2/3 have been
# executed independently.

def gather_rankings(stop_words, topics):
    rankings = {"Baseline1": {}, "Baseline2": {}, "ModelC": {}}

    for i in range(101, 151):
        topic_id = "R" + str(i)
        if topic_id not in topics:
            continue
        dataset_folder = DATASET_ROOT + "/Dataset" + str(i)
        if not os.path.isdir(dataset_folder):
            continue

        coll_cache = None  # lazy parse - only if we need to recompute

        for model in ("Baseline1", "Baseline2", "ModelC"):
            rpath = ranking_path(model, topic_id)
            if os.path.isfile(rpath):
                rankings[model][topic_id] = load_ranking(rpath)
                continue

            # need to compute - parse the collection once and cache it
            if coll_cache is None:
                coll_cache = docParser(stop_words, dataset_folder)

            if model == "Baseline1":
                df_dict = df_fn(coll_cache)
                scores  = bm25(coll_cache, topics[topic_id], df_dict)
            elif model == "Baseline2":
                scores  = jm_lm(coll_cache, topics[topic_id])
            else:
                scores  = model_c(coll_cache, topics[topic_id])

            ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
            rankings[model][topic_id] = [d for d, _ in ranked]

    # print(rankings)
    return rankings

# compute_tables
# Produce the three metric tables. Rows are R101..R150 plus a summary row
# (MAP for AP, Average for P@10 / DCG@10), columns are the three models.

def compute_tables(rankings, topics):
    models = ["Baseline1", "Baseline2", "ModelC"]
    rows = sorted(topics.keys(), key=lambda r: int(r[1:]))

    ap_rows  = {}
    p10_rows = {}
    dcg_rows = {}

    for topic_id in rows:
        judge_path = JUDGE_ROOT + "/Dataset" + topic_id[1:] + ".txt"
        if not os.path.isfile(judge_path):
            continue
        relmap = load_relevance(judge_path)
        # print(topic_id, judge_path)

        ap_rows[topic_id]  = {}
        p10_rows[topic_id] = {}
        dcg_rows[topic_id] = {}

        for model in models:
            ranked = rankings[model].get(topic_id, [])
            ap_rows[topic_id][model]  = average_precision(ranked, relmap)
            p10_rows[topic_id][model] = precision_at_k(ranked, relmap, CUTOFF)
            dcg_rows[topic_id][model] = dcg_at_k(ranked, relmap, CUTOFF)

    ap_df  = pd.DataFrame.from_dict(ap_rows,  orient="index", columns=models)
    p10_df = pd.DataFrame.from_dict(p10_rows, orient="index", columns=models)
    dcg_df = pd.DataFrame.from_dict(dcg_rows, orient="index", columns=models)

    # append summary rows
    ap_df.loc["MAP"]      = ap_df.mean()
    p10_df.loc["Average"] = p10_df.mean()
    dcg_df.loc["Average"] = dcg_df.mean()

    return ap_df, p10_df, dcg_df

# bar_chart
# Bar chart of the three models on a single metric, using the summary row
# (MAP for AP, Average for P@10 / DCG@10).

def bar_chart(df_table, metric_name, summary_label, out_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    summary = df_table.loc[summary_label]
    models = summary.index.tolist()
    values = summary.values
    ax.bar(models, values, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylabel(metric_name)
    ax.set_title(metric_name + " - averaged over 50 topics")
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    # print(out_path)

# Model_C grid search
# Run Model_C over a small grid of (TOP_K_DOCS, TOP_M_TERMS) values and
# record the MAP across all 50 datasets for each combination. The grid is
# written to ModelC_GridSearch.csv and supports the discussion required
# by Task 4(b).

def grid_search_model_c(stop_words, topics):
    k_values = [5, 10, 20, 35]
    m_values = [5, 10, 20, 30]

    results = []
    for k in k_values:
        for m in m_values:
            ap_sum = 0.0
            n = 0
            for i in range(101, 151):
                topic_id = "R" + str(i)
                dataset_folder = DATASET_ROOT + "/Dataset" + str(i)
                judge_path = JUDGE_ROOT + "/Dataset" + str(i) + ".txt"
                if topic_id not in topics:
                    continue
                if not os.path.isdir(dataset_folder) or not os.path.isfile(judge_path):
                    continue

                coll = docParser(stop_words, dataset_folder)
                scores = model_c(coll, topics[topic_id], k, m)
                ranked = [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
                relmap = load_relevance(judge_path)
                ap_sum += average_precision(ranked, relmap)
                n += 1

            map_score = ap_sum / n if n > 0 else 0.0
            results.append({"TOP_K_DOCS": k, "TOP_M_TERMS": m, "MAP": map_score})
            print(f"  grid k={k:2d}, m={m:2d}  ->  MAP={map_score:.4f}")

    return pd.DataFrame(results)

# Main

def main():
    # load stop words from file
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words_string = f.read().strip()
        stop_words_list = stop_words_string.split(",")
    # print(stop_words_list)

    # parse all 50 topics (R101 - R150), title only
    topics = topicsParser(QUERIES_FILE, stop_words_list)
    # print(topics)

    # 1. gather rankings for all three models (uses saved .dat files if present)
    rankings = gather_rankings(stop_words_list, topics)

    # 2. compute the three metric tables
    ap_df, p10_df, dcg_df = compute_tables(rankings, topics)

    # 3. save tables to CSV
    ap_df.to_csv(RESULTS_DIR + "/Table1_AveragePrecision.csv",
                 float_format="%.4f", index_label="Topic")
    p10_df.to_csv(RESULTS_DIR + "/Table2_PrecisionAt10.csv",
                  float_format="%.4f", index_label="Topic")
    dcg_df.to_csv(RESULTS_DIR + "/Table3_DCG10.csv",
                  float_format="%.4f", index_label="Topic")

    print("=== Table 1 - Average Precision (MAP row at bottom) ===")
    print(ap_df.tail(6).to_string())
    print()
    print("=== Table 2 - Precision@10 (Average row at bottom) ===")
    print(p10_df.tail(6).to_string())
    print()
    print("=== Table 3 - DCG@10 (Average row at bottom) ===")
    print(dcg_df.tail(6).to_string())
    print()

    # 4. bar charts
    bar_chart(ap_df,  "MAP",    "MAP",     RESULTS_DIR + "/MAP_BarChart.png")
    bar_chart(p10_df, "P@10",   "Average", RESULTS_DIR + "/P10_BarChart.png")
    bar_chart(dcg_df, "DCG@10", "Average", RESULTS_DIR + "/DCG10_BarChart.png")

    # 5. Model_C parameter grid search (supports the Task 4(b) discussion)
    print("=== Model_C grid search over (TOP_K_DOCS, TOP_M_TERMS) ===")
    grid = grid_search_model_c(stop_words_list, topics)
    grid.to_csv(RESULTS_DIR + "/ModelC_GridSearch.csv",
                float_format="%.4f", index=False)
    best = grid.sort_values("MAP", ascending=False).iloc[0]
    print(f"Best setting: k={int(best['TOP_K_DOCS'])} m={int(best['TOP_M_TERMS'])} MAP={best['MAP']:.4f}")

if __name__ == "__main__":
    main()
