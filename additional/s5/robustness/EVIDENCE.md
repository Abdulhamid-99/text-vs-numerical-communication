# Sensitivity of retrieval contrasts to individual dependency components

On modified ArguAna, the original BGE sign channel led the selected text channel by 0.02345 NDCG@10. Deleting any one of the 122 held-out components gave a difference between +0.02114 and +0.02615. Omitting component 74 (7 queries) gave the smallest difference. Omitting component 80 (14 queries) gave the largest. No individual component accounted for the direction of this result. With the size-matched static encoder, all 122 deletions favored text.

| Dataset | Queries / components | Encoder and width | Full sign minus text | Range after one deletion |
| --- | ---: | --- | ---: | ---: |
| Modified ArguAna | 989 / 122 | BGE, 384 | +0.02345 | +0.02114 to +0.02615 |
| | | Static, 256 | −0.06487 | −0.06722 to −0.06178 |
| | | Static, 384 | −0.03956 | −0.04199 to −0.03619 |
| BRIGHT Biology | 103 / 100 | BGE, 384 | +0.01124 | +0.00384 to +0.01766 |
| | | Static, 256 | −0.01779 | −0.02108 to −0.01307 |
| | | Static, 384 | −0.01042 | −0.01470 to −0.00483 |
| SciFact | 300 / 247 | BGE, 384 | −0.05924 | −0.06635 to −0.05461 |
| | | Static, 256 | −0.12861 | −0.13239 to −0.12318 |
| | | Static, 384 | −0.10266 | −0.10790 to −0.09790 |

The matched 384-coordinate comparison subtracts the BGE sign-minus-text difference from the static sign-minus-text difference within each query. For modified ArguAna the full change was −0.06301, and its deletion range was −0.06561 to −0.05779. Both sign packets occupy 56 bytes including the header. The complete summary also provides this comparison for both transfers.

## Interpretation and method

This retrospective diagnostic asks how much an observed mean changes if one group of related queries is absent. It retains the original component assignments. ArguAna groups debate-related cases and merges groups linked by exact normalized query or target content. BRIGHT groups queries linked through shared normalized gold document content or a shared gold source-page basename. SciFact links queries with shared relevant document IDs or identical normalized query text. IDs are local to each dataset.

For each eligible omission the analysis removes all queries assigned to that component from both channels. It then averages the remaining paired NDCG@10 differences with equal weight per query. The tables report every omission and the observed minimum and maximum. Rankings, indexes, component definitions and channel selections stay fixed. There are no missing query pairs.

The original bootstrap estimates sampling uncertainty by drawing components with replacement. The deletion diagnostic identifies sensitivity to one observed component at a time. Its extrema have no assigned confidence level. For example, BRIGHT's original BGE bootstrap interval of −0.01949 to +0.04338 includes zero even though every one-component deletion yields a positive point estimate. These results cannot establish BRIGHT superiority, robustness to simultaneous removal of several components, or generalization to a new dataset. This analysis collects no new queries and performs no model inference.

## Replay and provenance

From this directory run `python component_influence.py --verify` with Python 3.8 or newer. Python's standard library suffices. For a fresh export, run `python component_influence.py --input measurements.csv --output-dir new_results`. Both file arguments support absolute paths. The script verifies the input digest, all 1,392 query pairs, component coverage, valid NDCG scores and packet lengths. For all 1,876 deletions, it checks the result against direct filtering of the original rows before exporting it.

- `measurements.csv` is byte-identical to the member of `second_encoder_measurements.zip` inside the submitted `Supplement_S4.zip`. SHA-256 is `34c21b782f205f82492f50bcb0b0333a51166936076aaf4225b12347e39eb345`. Each anonymized query row already contains scores from both encoders paired by original query ID, the dataset-specific component ID and packet sizes. There is no need to join opaque row identifiers to other tables.
- `component_influence_summary.csv` reports 12 contrasts and identifies the component and query count for each extremum. The static-minus-BGE rows use the paired difference between the two within-encoder contrasts.
- `component_deletions.csv` gives the omitted and retained counts, retained query mean and change from the full estimate for every deletion. All effects are measured in NDCG@10 units.

The accompanying query measurements derive from [BEIR ArguAna](https://huggingface.co/datasets/BeIR/arguana), [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) and [BRIGHT Biology](https://huggingface.co/datasets/xlangai/BRIGHT). The original release identifies the BEIR-derived measurements under CC BY-SA 4.0 and the BRIGHT-derived measurements under CC BY 4.0. The source table is unchanged. The deletion statistics and analysis code are additions for this revision.
