Within-family PCA fidelity and query-level retrieval strata

Run from this directory with Python 3.11 or newer, NumPy and SciPy. The reported release was run with Python 3.13, NumPy 2.3.5 and SciPy 1.18.1. This is a retrospective reviewer-requested analysis of previously measured outputs. It makes no new neural calls.

  python replay_summaries.py

The command reads the three measurement tables, calculates the four PCA cells, 30 retrieval strata and 15 between-stratum differences and compares the resulting CSV bytes with the supplied tables. protocol.txt specifies the post-review analysis, units, thresholds, bootstrap scheme, coverage convention and handling of empty strata. Standalone replay needs no network, source query text or benchmark downloads. The descriptive probability_failure_has_larger_rse column is the fraction of failure-success pairs for which the failure has a larger post-packet error. Ties receive half weight.

Input and output tables

pca_families.csv contains the 256 matched PCA errors and observed primary successes under full delivery. pca_summary.csv gives per-cell medians by task success, a success-rate contrast for the within-cell median error split, intervals and a descriptive rank-concordance measure. Percentages apply to the RSE columns. success_delta and its interval are on the 0 to 1 probability scale before subtraction, so a difference of 0.10 is 10 percentage points.

retrieval_development_features.csv contains word count, mean IDF and token coverage for 412 development queries in original split order. retrieval_queries.csv contains the paired NDCG@10, actual complete packet sizes in bytes, shortest full packet size and the word count, mean IDF and token coverage for each of 1,392 held-out queries. No query text or document contents are included. Component labels are meaningful only within their dataset.

retrieval_strata.csv gives the paired estimates and pointwise intervals. In every split the lower group includes the cutoff. In full_packet_bytes the lower group is the set whose full text fits the 64-byte cap. Only the two development cutoffs are shared across domains. domain_length and domain_idf are within-dataset median sensitivity checks. The coverage column averages the fraction of known tokens per query. retrieval_interactions.csv gives the higher-stratum numerical-minus-text difference minus the lower-stratum difference and its interval. Empty entries indicate that an estimate or interval could not be reported. valid_bootstrap counts defined replicates contributing to an interval. A single resampled component can contribute multiple queries in both strata.

Full source verification

analyze.py reads the original ArguAna semantic_retrieval archive and the two transfer directories. Specify their locations and the frozen project code with --arguana, --transfers and --code. Use --output to select a fresh directory for the new tables. This produces new analysis tables and run_receipt.json, including input hashes. The project code contains Supplement S2, Supplement S3, state_replay/observations.zip and the retrieval packet archive.

verify_offline.py independently computes the underlying NDCG@10 measurements from rankings and relevance judgments and checks physical packet lengths, PCA errors and join keys. Supply --code, --arguana, --transfer and --output. Add --compare to verify all exported tables against the raw runs. verification.json records this deeper comparison. The scripts distinguish missing execution evidence from a completed ranking with zero relevance.

The derived retrieval measurements refer to BEIR ArguAna and SciFact, and to BRIGHT Biology. The original manuscript identifies the dataset sources and the changes to the internal ArguAna split. The BEIR-derived measurements retain CC BY-SA 4.0 and the BRIGHT-derived measurements retain CC BY 4.0 attribution, following the original project release.

ArguAna   https://huggingface.co/datasets/BeIR/arguana
SciFact   https://huggingface.co/datasets/BeIR/scifact
BRIGHT    https://huggingface.co/datasets/xlangai/BRIGHT
