IFN647 - Assignment 2 - Group 10
================================

Members:
    Nam Phong Le      (n12122882)
    Khang Vo          (n12043052)
    Nhu Hieu Nguyen   (n12194778)


Folder layout
-------------

    task1.py                Doc class, helpers, Baseline1 (BM25)
    task2.py                Baseline2 (Jelinek-Mercer LM)
    task3.py                Model_C (JM + PRF + KL-Divergence re-ranking)
    task4.py                Evaluation (MAP, P@10, DCG@10) + grid search
    task5.py                Paired t-tests (numpy only)
    task6.py                Application scenario + future work
    readme.txt              This file
    common-english-words.txt  Stop-word list (from Assignment 1)
    Topics.txt              Topic definitions (or Queries-1.txt fallback)
    Doc_Collection/         Dataset101..Dataset150        (or DataSets/)
    Relevant_Judgements/    Dataset101.txt..Dataset150.txt (or EvaluationBenchmark/)

Outputs (written into this folder):

    ModelOutputs/Baseline1_R{nnn}_Ranking.dat
    ModelOutputs/Baseline2_R{nnn}_Ranking.dat
    ModelOutputs/ModelC_R{nnn}_Ranking.dat
    Table1_AveragePrecision.csv
    Table2_PrecisionAt10.csv
    Table3_DCG10.csv
    MAP_BarChart.png, P10_BarChart.png, DCG10_BarChart.png
    ModelC_GridSearch.csv
    tTestResults.csv


Dependencies
------------

    nltk         (SnowballStemmer - Porter2)
    numpy        (paired t-test)
    pandas       (CSV tables)
    matplotlib   (bar charts)

Install with:

    pip install nltk numpy pandas matplotlib


How to run
----------

Execute the scripts in order from inside this folder:

    python task1.py     # writes 50 Baseline1_R*.dat
    python task2.py     # writes 50 Baseline2_R*.dat
    python task3.py     # writes 50 ModelC_R*.dat
    python task4.py     # writes 3 CSV tables, 3 bar charts, grid search CSV
    python task5.py     # writes tTestResults.csv
    python task6.py     # prints the application-scenario discussion

task4.py is self-contained - if a model's .dat file is missing it will
compute the ranking inline.


Implementation notes
--------------------

  - Document and query preprocessing share preprocess_text(): HTML-entity
    strip, XML-tag strip, drop punctuation and digit-bearing tokens,
    lowercase, drop stop-words and tokens of length <= 2, Porter2 stem.
  - Each topic is represented by its <title> only (per the brief).
  - BM25 (Equation 1) uses the Lucene-form IDF
        log10( 1 + (N - n_t + 0.5) / (n_t + 0.5) )
    with k1 = 1.2, k2 = 500, b = 0.75.
  - JM (Equation 2) uses lambda = 0.3.
  - Model_C: TOP_K_DOCS = 15 (chosen as the smallest K on the MAP plateau
    in ModelC_GridSearch.csv; K >= 20 plateaus around MAP=0.496).
  - task5 implements the paired t-test with numpy only; the Student-t
    two-sided p-value is evaluated via the regularized incomplete beta
    function (continued-fraction expansion), so scipy is not required.
