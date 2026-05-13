IFN647 - Assignment 2 - Nguyen submission code
================================================

This folder is self-contained: every input file required to reproduce the
results is included inside the folder, so the scripts can be run without
needing any sibling directories from the assignment_2 workspace.

The code is organised in the same style as the Assignment 1 submission:
a Doc class with explicit accessor / mutator methods, a shared
preprocessing helper (preprocess_text), and one script per task. Tasks
2 - 5 reuse the helpers in task1.py via standard "from task1 import ..."
statements.

Folder layout
-------------

    Nguyen_Asm2_code/                    this folder
    +-- task1.py                         Doc class, helpers, Baseline1 (BM25)
    +-- task2.py                         Baseline2 (Jelinek-Mercer LM)
    +-- task3.py                         Model_C (BM25 + pseudo-relevance feedback)
    +-- task4.py                         evaluation (MAP, P@10, DCG@10) + grid search
    +-- task5.py                         paired t-tests (numpy only)
    +-- task6.py                         application scenario + future work
    +-- readme.txt                       this file
    +-- common-english-words.txt         stop-word list (copied from Assignment 1)
    +-- Queries-1.txt                    50 topic definitions
    +-- DataSets/                        Dataset101 ... Dataset150 (XML documents)
    +-- EvaluationBenchmark/             Dataset101.txt ... Dataset150.txt (relevance judgements)

Outputs are written inside this folder as well:

    ModelOutputs/Baseline1_R{nnn}_Ranking.dat
    ModelOutputs/Baseline2_R{nnn}_Ranking.dat
    ModelOutputs/ModelC_R{nnn}_Ranking.dat
    Table1_AveragePrecision.csv
    Table2_PrecisionAt10.csv
    Table3_DCG10.csv
    MAP_BarChart.png
    P10_BarChart.png
    DCG10_BarChart.png
    ModelC_GridSearch.csv
    tTestResults.csv


Dependencies
------------

Approved Assignment 2 libraries used:

    nltk         (SnowballStemmer - the Porter2 algorithm)
    numpy        (matrix ops, t-distribution evaluation)
    pandas       (CSV tables)
    matplotlib   (bar charts)

Tested with Python 3.13. Install with:

    pip install nltk numpy pandas matplotlib


How to run
----------

Execute the scripts in order from inside this folder:

    python task1.py     # writes 50 Baseline1_R*.dat files
    python task2.py     # writes 50 Baseline2_R*.dat files
    python task3.py     # writes 50 ModelC_R*.dat files
    python task4.py     # writes 3 CSV tables, 3 bar charts, grid search CSV
    python task5.py     # writes tTestResults.csv
    python task6.py     # prints the application-scenario discussion

task4.py is self-contained - if a model's .dat file is missing it will
compute the ranking inline, so it can be run before task1/2/3 if needed.


Implementation notes
--------------------

  - Document and query preprocessing both call the same preprocess_text()
    helper: HTML-entity strip, XML-tag strip (manual, no library), drop
    punctuation, drop tokens containing digits, lowercase, drop stop-words,
    drop tokens of length <= 2, then Porter2 stem.
  - Each topic is represented by its title only (per the assignment brief).
  - BM25 uses the Lucene-form IDF given in Equation 1 of the brief:
        log( 1 + (N - n_t + 0.5) / (n_t + 0.5) )
    with k1 = 1.2, k2 = 500, b = 0.75.
  - JM language model uses lambda = 0.3 per the assignment brief.
  - Model_C default parameters: TOP_K_DOCS = 5, TOP_M_TERMS = 5
    (chosen as the (K, M) row with the highest MAP in the grid search).
  - task5 implements paired t-tests with numpy only; the Student-t
    two-sided p-value is computed via the regularized incomplete beta
    function I_x(a, b) (continued-fraction expansion). No scipy import.
