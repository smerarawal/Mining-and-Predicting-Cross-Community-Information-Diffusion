# Predicting diffusion after six hours

## Main result

The equal-weight LightGBM, CatBoost and XGBoost ensemble detected 5,669 of 7,009 positives on the same 16,639 test clusters as V2. It produced 3,424 false alerts. V2 detected 5,114 with 4,319 false alerts. The new model still missed 1,340 positives. Pooled F1 rose from 62.21% to 70.41%, average precision from 67.49% to 76.13%, and AUROC from 0.714 to 0.809. The Brier score fell from 0.221 to 0.176. Scores have no separate probability calibration.

![Precision, ranking and feature importance](../outputs/v3/analysis.png)

## Data and design

Source [Stanford MemeTracker clustered quotes](https://snap.stanford.edu/memetracker/data.html), Leskovec, Backstrom and Kleinberg (2009). The full clustered archive contains 71,568 retrospective phrase clusters. We verified each start, early mention total, early hostname count and later new hostname count against V2. The event cache holds 528,014 records from [0,6) hours. The outcome is ten or more additional hostnames in [6,48) hours. Hostnames remove www. The archive's root phrase, future counts and IDs are excluded from model inputs. Time is taken as recorded.

Each test month from October 2008 to January 2009 uses a model fitted on all months before its validation month. The preceding month supplies F1 thresholds. Both splits require complete 48-hour labels before the next period. Test rows require 48 hours before February. Monthly test sizes are 6,020, 4,002, 3,503 and 3,114. Pooled scores combine month-specific models and thresholds. Individual AUROCs are 0.829, 0.807, 0.775 and 0.786. The positive rate rises from 35.5% to 53.1% across those months.

V3 updates host statistics from clusters whose outcomes have matured by the current cluster's start, including earlier test cases. Simulating this requires access to delayed labels. Weekly graph snapshots use that same past data. V2 kept history fixed. An August-only V3 fit with September threshold and updating host history reached 69.10% F1 and 0.796 AUROC. Monthly refitting and threshold updates together added 1.32 points. The overall V2 comparison changes several factors at once.

## What helped

For the same LightGBM configuration, adding detailed timing and calendar features to the activity baseline gained 1.55 F1 points. Adding media, URL structure and phrase statistics gained 4.61 points. Historical host features added 2.03 points. Average host success and dominant phrase length ranked highly by CatBoost mean absolute SHAP on the first 500 test cases each month. These associations do not establish cause. Adding a 15% TF-IDF logistic score to the ensemble cost 0.63 points. Removing the first week from training rows while retaining it for historical features changed F1 by −0.15 points.

The graph and pattern block gained 0.13 points with a 95% interval from −0.13 to +0.38. It includes PageRank, approximate unweighted betweenness (32 sampled sources) and Louvain on the 300 most frequent historical hosts, unambiguous adjacent adoption counts and pair counts among the first 12 hosts. Co-occurrence confidence uses all historical host appearances in the denominator. Sequence ties are skipped for transitions. Tied first-host features and tied dominant phrases can depend on archive order. On 16,100 clusters without tied adoption times, V3 F1 was 69.50% versus 61.01% for V2.

Separately, PrefixSpan found 2,793 length-two or length-three subsequences after removing tied adoptions. FP-Growth produced 5,144 directed co-occurrence rules from frequent pairs, with support, confidence and lift. Both use a minimum of 30 clusters in the August fitting set. These catalogs are descriptive and do not enter the classifier. The leading sequence starts with us.rd.yahoo.com, a redirect host. In 12,256 test clusters without that host early, V3 AUROC was 0.797 versus 0.681 for V2. This subgroup check does not remove redirects from training or outcomes.

## Uncertainty and alert policy

Paired resampling of calendar weeks (3,000 draws) gives a descriptive 95% interval of +7.35 to +9.11 F1 points over V2. This conditions on fitted models and thresholds. It excludes model selection uncertainty and cannot guarantee performance under future drift. A separate sensitivity analysis chose the highest recall satisfying 70% validation precision. Pooled test precision was 69.92% with recall 61.68%. Three months missed the precision target. The F1 policy is preferable when missed viral trends are costly.

The archive groups variants using future information and selects recurring phrases. Early variants can thus carry retrospective selection information. Median early phrase length shifts from four words in August to 19 in January. The test period has already informed research decisions. Treat results as retrospective exploratory evidence. The strongest next validation would use raw monthly quotes, assign clusters online, and freeze the policy before evaluating a new time period. Embeddings and neural models were not evaluated.

## Reproduction

Use Python 3.12. From the project root install requirements-v3.txt and run the following. The packaged notebook uses the cached files and Kaggle CPU libraries. For the optional pattern rebuild install mlxtend 0.23.1 and prefixspan 0.5.2. Older library versions can change numerical results.

```bash
python -m unittest discover -s src -p 'test_v3.py'
python src/train_v3.py
python src/report_v3.py
python src/checks_v3.py
python src/audit_v3.py
python src/mining_v3.py
```

To regenerate caches first, keep cascades_v2.csv in original order and run the following. The V2 scripts document construction of the index.

```bash
curl -fL https://snap.stanford.edu/memetracker/srcdata/clust-qt08080902w3mfq5.txt.gz -o clusters.gz
python src/events_v3.py clusters.gz
python src/features_v3.py
python src/history_v3.py
```

Archive SHA256 07875c309cf31551fce87c3394f271a49b925b08624260c91049c938e6205f7f. The standalone ZIP includes V2 scores and index as references. The Git bundle assumes V2 is already present. See outputs/v3 for the full comparison, thresholds, predictions, weekly intervals, subgroup checks, mining tables and feature importance.
