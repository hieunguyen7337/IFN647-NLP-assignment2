# IFN647 - Assignment 2 - Group 10
# Members:
#   - Nam Phong Le     (n12122882)
#   - Khang Vo         (n12043052)
#   - Nhu Hieu Nguyen  (n12194778)
#
# Task 4 - Evaluation and Validation
#
# Evaluate Baseline1, Baseline2 and Model_C using the relevance judgements
# (Relevant_Judgements/Dataset{i}.txt). Three effectiveness measures:
#   - Average Precision  + MAP
#   - Precision @ 10     + Average
#   - DCG @ 10           + Average        DCG_p = rel_1 + sum_{i=2..p} rel_i / log2(i)
#
# Outputs:
#   Table1_AveragePrecision.csv
#   Table2_PrecisionAt10.csv
#   Table3_DCG10.csv
#   MAP_BarChart.png, P10_BarChart.png, DCG10_BarChart.png
#   ModelC_GridSearch.csv  - validation log for Model_C parameter TOP_K_DOCS
#
# Validation strategy (Task 4(b)):
#   - Model_C has one tuning parameter, TOP_K_DOCS, the number of pseudo-
#     relevant documents used to estimate the relevance language model.
#   - Grid search over K in {3, 5, 10, 15, 20, 25, 30}, scored by MAP across
#     all 50 datasets. The chosen K is the smallest value on the MAP plateau
#     - large enough to capture useful feedback, small enough to limit
#     topic drift from noisy non-relevant seeds.

import os
import math
import pandas as pd
import matplotlib.pyplot as plt

from task1 import (
    docParser, topicsParser, bm25, df as df_fn, _resolve_existing,
    STOPWORDS_FILE, QUERIES_FILE, DATASET_ROOT, OUTPUT_DIR,
)
from task2 import jm_lm
from task3 import model_c

JUDGE_ROOT  = _resolve_existing("Relevant_Judgements", "EvaluationBenchmark")
RESULTS_DIR = "."
CUTOFF      = 10   # p in P@10 and DCG@10


# Relevance judgement loader: each line is "<topic_id> <doc_id> <rel>".
def load_relevance(path):
    relmap = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                relmap[parts[1]] = int(parts[2])
    return relmap

# Ranking loader: skip header rows by accepting only lines whose first
# token is a numeric docID.
def load_ranking(path):
    ranked = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].isdigit():
                ranked.append(parts[0])
    return ranked


# Effectiveness measures
def average_precision(ranked, relmap):
    R = sum(1 for r in relmap.values() if r == 1)
    if R == 0:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if relmap.get(doc_id, 0) == 1:
            hits += 1
            sum_prec += hits / rank
    return sum_prec / R

def precision_at_k(ranked, relmap, k=CUTOFF):
    top_k = ranked[:k]
    hits  = sum(1 for d in top_k if relmap.get(d, 0) == 1)
    return hits / k

def dcg_at_k(ranked, relmap, k=CUTOFF):
    if not ranked:
        return 0.0
    score = float(relmap.get(ranked[0], 0))
    for i in range(2, k + 1):
        if i - 1 >= len(ranked):
            break
        rel = relmap.get(ranked[i - 1], 0)
        if rel != 0:
            score += rel / math.log2(i)
    return score


def ranking_path(model_name, topic_id):
    return OUTPUT_DIR + "/" + model_name + "_" + topic_id + "_Ranking.dat"


# Load rankings from saved .dat files; recompute inline if any file is
# missing so task4 can be run standalone.
def gather_rankings(stop_words, topics):
    rankings = {"Baseline1": {}, "Baseline2": {}, "ModelC": {}}

    for i in range(101, 151):
        topic_id = "R" + str(i)
        dataset_folder = DATASET_ROOT + "/Dataset" + str(i)
        if topic_id not in topics or not os.path.isdir(dataset_folder):
            continue

        coll_cache = None
        for model in ("Baseline1", "Baseline2", "ModelC"):
            rpath = ranking_path(model, topic_id)
            if os.path.isfile(rpath):
                rankings[model][topic_id] = load_ranking(rpath)
                continue

            if coll_cache is None:
                coll_cache = docParser(stop_words, dataset_folder)

            if model == "Baseline1":
                df_dict = df_fn(coll_cache)
                scores  = bm25(coll_cache, topics[topic_id]["terms"], df_dict)
            elif model == "Baseline2":
                scores  = jm_lm(coll_cache, topics[topic_id]["terms"])
            else:
                scores  = model_c(coll_cache, topics[topic_id]["terms"])

            ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
            rankings[model][topic_id] = [d for d, _ in ranked]

    return rankings


# Build Tables 1-3 with rows R101..R150 and a summary row at the bottom
# (MAP for AP, Average for P@10 and DCG@10).
def compute_tables(rankings, topics):
    models = ["Baseline1", "Baseline2", "ModelC"]
    rows = sorted(topics.keys(), key=lambda r: int(r[1:]))

    ap_rows, p10_rows, dcg_rows = {}, {}, {}
    for topic_id in rows:
        judge_path = JUDGE_ROOT + "/Dataset" + topic_id[1:] + ".txt"
        if not os.path.isfile(judge_path):
            continue
        relmap = load_relevance(judge_path)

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

    ap_df.loc["MAP"]      = ap_df.mean()
    p10_df.loc["Average"] = p10_df.mean()
    dcg_df.loc["Average"] = dcg_df.mean()

    return ap_df, p10_df, dcg_df


# Bar chart of the three models on a single metric using the summary row.
def bar_chart(df_table, metric_name, summary_label, out_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    summary = df_table.loc[summary_label]
    ax.bar(summary.index.tolist(), summary.values,
           color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylabel(metric_name)
    ax.set_title(metric_name + " - averaged over 50 topics")
    for i, v in enumerate(summary.values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# Grid search for Model_C's TOP_K_DOCS parameter, MAP-scored over all 50
# datasets. Supports the validation discussion required by Task 4(b).
def grid_search_model_c(stop_words, topics):
    k_values = [3, 5, 10, 15, 20, 25, 30]

    rows = []
    for k in k_values:
        ap_sum, n = 0.0, 0
        for i in range(101, 151):
            topic_id = "R" + str(i)
            dataset_folder = DATASET_ROOT + "/Dataset" + str(i)
            judge_path     = JUDGE_ROOT + "/Dataset" + str(i) + ".txt"
            if topic_id not in topics:
                continue
            if not os.path.isdir(dataset_folder) or not os.path.isfile(judge_path):
                continue

            coll   = docParser(stop_words, dataset_folder)
            scores = model_c(coll, topics[topic_id]["terms"], k)
            ranked = [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
            relmap = load_relevance(judge_path)
            ap_sum += average_precision(ranked, relmap)
            n += 1

        map_score = ap_sum / n if n > 0 else 0.0
        rows.append({"TOP_K_DOCS": k, "MAP": map_score})
        print(f"  grid k={k:2d}  ->  MAP={map_score:.4f}")

    return pd.DataFrame(rows)


def main():
    with open(STOPWORDS_FILE, "r", encoding="utf-8") as f:
        stop_words = f.read().strip().split(",")

    topics = topicsParser(QUERIES_FILE, stop_words)

    rankings = gather_rankings(stop_words, topics)
    ap_df, p10_df, dcg_df = compute_tables(rankings, topics)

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

    bar_chart(ap_df,  "MAP",    "MAP",     RESULTS_DIR + "/MAP_BarChart.png")
    bar_chart(p10_df, "P@10",   "Average", RESULTS_DIR + "/P10_BarChart.png")
    bar_chart(dcg_df, "DCG@10", "Average", RESULTS_DIR + "/DCG10_BarChart.png")

    print("=== Model_C grid search over TOP_K_DOCS ===")
    grid = grid_search_model_c(stop_words, topics)
    grid.to_csv(RESULTS_DIR + "/ModelC_GridSearch.csv",
                float_format="%.4f", index=False)
    best = grid.sort_values("MAP", ascending=False).iloc[0]
    print(f"Best setting: k={int(best['TOP_K_DOCS'])}  MAP={best['MAP']:.4f}")


if __name__ == "__main__":
    main()
