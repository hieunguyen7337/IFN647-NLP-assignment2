# Task 6 - Application Scenario and Future Work
# IFN647 Assignment 2 - Information Retrieval and Ranking
#
# The detailed discussion lives in the final report; this script just
# prints the structured talking points so the deliverable folder is
# self-contained.

APPLICATION_SCENARIO = """\
Application scenario - Compliance evidence retrieval for an investigative team

Investigators in a regulator's economic-crime branch routinely sift news
archives and internal case files for evidence of corporate misconduct.
A typical workflow:
  1. An analyst is assigned a topic (e.g. "Economic espionage" or
     "WTO trade debates") that may cover thousands of documents across
     multiple jurisdictions.
  2. The analyst needs to surface the most relevant items quickly so
     they can hand-review the top 10-20 before drafting a brief.
  3. The corpus is closed (no public web crawl), the topics are short
     and uncontrolled, and the analyst has no time to provide explicit
     relevance feedback.

Model_C (BM25 + pseudo-relevance feedback) maps directly onto this
workflow: it works on a fixed document collection, accepts short queries,
and improves recall on under-specified topics by automatically expanding
the query with terms harvested from likely-relevant documents.
"""

ETHICAL_CONSIDERATIONS = """\
Ethical considerations

  - Data privacy. The source corpus (RCV1) is licensed news copy; a real
    deployment may include personal communications. Preprocessing must
    avoid persisting raw documents in the retrieval index and access
    must be logged and audited.
  - Topical bias. Pseudo-relevance feedback amplifies whatever the
    top-K seed documents contain. If those seeds over-represent a
    region, language, or political stance, expansion terms inherit that
    skew and downstream retrieval reinforces it.
  - Fairness across user groups. Different analyst teams may issue
    structurally different queries (e.g. shorter or jargon-heavy);
    average-case tuning can disadvantage minority query styles.
  - Transparency. BM25 plus a list of expansion terms is auditable -
    every score component can be inspected - but the choice of K and M
    is opaque to end users without explicit documentation.
  - Provenance. A ranked list shown to an investigator may influence a
    real-world decision; the system should expose source metadata
    alongside each result so users can judge credibility.
"""

FUTURE_WORK = """\
Future work and mitigations

  - Learning-to-rank. Replace the hand-coded BM25+PRF re-ranker with a
    learned model (e.g. LambdaMART or a cross-encoder) trained on the
    relevance judgements; use BM25+PRF as the first-stage retriever to
    keep latency tractable.
  - Better expansion-term selection. Replace simple frequency pooling
    with an RM3-style mixture (lambda * RM1 + (1-lambda) * original
    query) and weight expansion terms by their KL divergence against
    the collection language model.
  - Personalised K and M. Calibrate (K, M) per topic family, not
    globally, using the validation strategy from Task 4 as a per-cluster
    search rather than one-size-fits-all.
  - Bias auditing. Periodically re-evaluate the expansion-term lists
    against a held-out fairness benchmark to detect drift; if drift is
    detected, fall back to baseline BM25 with no expansion.
  - Explainability surface. Show the analyst the expansion terms used,
    the original query, and the matched terms per document so the
    ranking decision is inspectable.
  - Privacy-preserving deployment. Keep the model and index inside the
    organisation's perimeter; never transmit raw documents to external
    services for embedding or scoring.
"""

def main():
    print(APPLICATION_SCENARIO)
    print(ETHICAL_CONSIDERATIONS)
    print(FUTURE_WORK)

if __name__ == "__main__":
    main()
