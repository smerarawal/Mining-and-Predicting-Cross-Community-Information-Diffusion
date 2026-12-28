# Predicting adoption by ten additional hosts

Run from the repository root with Python 3.11 or 3.12. Install dependencies with `python -m pip install -r requirements-v2.txt`. Run `python -m unittest discover -s src -p test_v2.py` and `python src/evaluate_v2.py`. The Kaggle notebook embeds the same evaluation code and takes cascades_v2.csv as input. No GPU needed.

To rebuild the CSV in original archive order, download the [Stanford clustered quotes](https://snap.stanford.edu/memetracker/srcdata/clust-qt08080902w3mfq5.txt.gz) and run `python src/extract_v2.py path/to/clusters.gz`. Cite Leskovec, Backstrom and Kleinberg, Meme-tracking and the Dynamics of the News Cycle (2009). Preserve file order for the every-tenth-row pilot flag.

## Design

The unit is a retrospective phrase cluster. A site is a hostname without www. Observe [0,6) hours from first appearance. Label positive when at least ten additional hosts appear in [6,48). Counts weight mentions by phrase frequency. The activity block adds hourly counts, sites first seen in hours 3–6, last adoption hour, site concentration and Blogspot count. The pattern block adds first-site frequency, distinct outgoing neighbors and maximum adjacent pair count among the first five sites. Paths stop at ties. The history block adds first-site success rate with five pseudo-successes and five pseudo-failures. Only training clusters with completed outcomes contribute to history.

Of 71,568 clusters, 44,651 train in August 2008, 9,130 validate in September and 16,639 test from October through January. Another 1,148 lack a complete outcome window within their split. Freeze training history for validation and test. Select by September F1 across thresholds 0.01–0.99 per model. No refit. Scores are uncalibrated. AP means average precision. The always-positive rule illustrates how much F1 can reward frequent alerts.

## Findings

The selected gradient boosting model at 0.23 flagged 5,114 true positives and 4,319 false positives, missing 1,895. F1 rose by 2.79 percentage points over the tuned count-only forest. The approximate 95% paired weekly bootstrap interval was +2.07 to +3.47 points across 2,000 resamples. This interval conditions on fitted models and does not capture selection uncertainty or future drift. The pattern block alone added 0.05 points with an interval spanning zero. Adding source success history contributed 1.62 points. The 15,012 test clusters outside the pilot scored 0.6241 F1 and 0.7151 AUROC.

## Limits and next experiment

The pilot already exposed some test outcomes. The outside-pilot subset shares calendar events and is a sensitivity check. Retrospective grouping, left truncation in August, syndication and archive selection restrict generalization. Adoption order gives no evidence of causation. The viral fraction climbed from 7.18% to 26.62% to 42.12%. Monthly AUROC fell from 0.756 to 0.649 by January. Inspect outputs/v2/metrics.csv before interpreting pooled results. The descriptive monthly figure includes boundary rows excluded from model evaluation.

For a new study, predefine a minimum precision or alert budget and use expanding monthly validation with a 48-hour gap. Compare against a source-rate-only model, exclude the first collection week as a sensitivity check, and repeat with redirect hosts removed. Reserve a fresh period from a compatible source before making prospective claims.
