# Text and Numerical Representations Under Shared Communication Budgets

**Abdulhamid B. Haras, Abdullah Alshanqiti, El-Tayeb K. Karrar and Emad Nabil**

Department of Computer Science, Islamic University of Madinah, Saudi Arabia

This repository accompanies our study of what two agents can communicate under a shared message budget. In the first experiment, a sender observes private information and sends generated text or a packet of model states to a second language model. In the second, a remote receiver uses a text message or a quantized query vector to rank documents. These tasks have different receivers and are evaluated separately.

The [development history](history/README.md) traces the May 2026 pilot, the original experiments and the two releases.

## How to cite the software

Haras, A. B., Alshanqiti, A., Karrar, E.-T. K., & Nabil, E. (2026). *Text and Numerical Representations Under Shared Communication Budgets* (v2) [Computer software]. GitHub. https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/tag/v2

Use [CITATION.cff](CITATION.cff) for the author names and identifiers. The citation points to [the code released on 24 December 2026](https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/90314536a36e57ad5a92c577d0ef0bf95de18594). If you run a different version, cite the tag or commit you used.

## Code and data permissions

You can run and privately adapt the original code for noncommercial research under the [Research Software License](LICENSE). This includes reproducing the results and running new experiments. Editors and reviewers may also use the code to assess the study. Keep the notices, cite the version you used and describe changes that affect your published results.

Commercial use and redistribution of the original or modified code require [prior written permission](https://github.com/Abdulhamid-99/text-vs-numerical-communication/issues) unless you already have that right. The code license preserves GitHub fork rights and leaves the publication terms of the article and journal supplements unchanged.

The [retrieval measurements](retrieval/secondary/README.md) derived from BEIR ArguAna and SciFact retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Those derived from BRIGHT retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [data sources](#experiment-inputs), [model notices](state_transfer/model_notices/) and [additional experiment instructions](additional/RERUN.md) for third-party materials.

## Additional experiments in [v2](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/tag/v2)

The follow-up experiments use the same held-out families and queries. We tested matched int4 and int8 coefficients, adaptive PCA rank, calibration on generated messages, constrained navigation decoding and a second retrieval encoder. We also evaluated two small-model QA implementations and checked the sensitivity of the estimates to the calibration families and retrieval groups.

The [results and code index](additional/README.md) links each analysis to its data and scripts. The [rerun guide](additional/RERUN.md) covers offline checks, five fresh PCA fits and new model runs. The [verification record](additional/VERIFICATION.md) lists what we reproduced in each case. The original protocol, comparisons, S1 to S3 and [November release](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/tag/experiment-records-v1) remain available.

## Reproduce the results

The [experiment records release](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/tag/experiment-records-v1) contains all 2,816 nonempty state-transfer packets and two extracts from the ArguAna model-call logs. [Download the ZIP](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/download/experiment-records-v1/experiment-records.zip) to check the original packet bytes with the [offline replay](state_replay/README.md).

Use a fresh Python 3.12 or 3.13 environment for v2. The commands below check both the original study and S4–S5. After installation the checks run offline on a CPU. They use the records in the checkout and require no separate downloads, model weights or GPU.

```sh
python -m pip install -r requirements-replay.txt
python verify.py
```

To check just the additional experiments, run `python -B additional/verify.py`. The checker stops on an incomplete record, a digest mismatch or a failed comparison. Use the pinned SciPy version for exact reproduction of the PCA interval table.

For the same checks in a Linux container, build the image once and run it with networking disabled.

```sh
docker build --platform linux/amd64 -f Dockerfile.replay -t paper-cpu-replay .
docker run --rm --network none paper-cpu-replay
```

The state-transfer results cover 64 paired families for each of two tasks, tested with Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Six of the 16 prespecified comparisons favored text after correction. On 989 held-out ArguAna queries, under a 64-byte ceiling, the selected text channel reached 0.6171 NDCG@10. The 56-byte sign packet reached 0.6405 and used 11.62% fewer message bytes on average. SciFact favored text, and the BRIGHT Biology interval included zero.

| To reproduce | Instructions |
| --- | --- |
| Additional experiments, supplementary tables and sensitivity analyses | [S4 and S5](additional/README.md) and [fresh runs](additional/RERUN.md) |
| State-transfer messages and answers using the two language models | [Docker, frozen inputs and model runs](state_transfer/README.md) |
| State-transfer scores from the recorded receiver answers and delivery decisions | [Offline state-transfer replay](state_replay/README.md) |
| ArguAna messages, byte counts and rankings from the benchmark and the encoder | [Retrieval experiment](retrieval/README.md) |
| Fixed 64-byte comparisons on BRIGHT Biology and SciFact | [Transfer experiments](retrieval/transfer/README.md) |
| ArguAna rankings from saved receiver inputs and sign packets | [Packet and ranking replay](replay/README.md) |
| Measured message budgets, fitted codec overhead and routing results | [Secondary retrieval comparisons](retrieval/secondary/README.md) |
| Paired uncertainty, byte savings and the journal tables | [ArguAna comparison](retrieval/replay/README.md) and [supplement checks](evidence/README.md) |

## Original verification in November 2026

On 23 November 2026, the fixed 64-byte comparison was run again from the original benchmark inputs and the pinned BGE checkpoint. The new runs covered 989 ArguAna queries, 103 BRIGHT Biology queries and 300 SciFact queries. Across the two channels, all 2,784 transmitted packets and all 2,784 top-ten rankings matched the archived outputs. The 343-candidate ArguAna development search was not repeated in this check.

For state transfer, the CPU replay rescored all 3,072 saved receiver answers and reproduced the 180 budget-sweep cells. One Qwen QA example was also run with separate sender and receiver containers, first with the archived image and again with the image rebuilt from the Dockerfile in this repository. Both produced the same 39 bytes of sender text, the same 7,084-byte PCA packet and the same correct receiver answer as the original run. The full 3,584 model generations were not repeated for this version.

## Experiment inputs

The language-model experiment uses synthetic questions and maps. The retrieval experiment uses the original benchmark distributions. Follow the study-specific instructions to obtain the pinned inputs. Model weights and benchmark text come from the upstream providers under their own terms.

| Input | Upstream source |
| --- | --- |
| Qwen2.5-7B-Instruct | [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Llama-3.1-8B-Instruct | [Meta model card and access terms](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| BGE-small-en-v1.5 | [BAAI model card](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| ArguAna | [BEIR distribution](https://huggingface.co/datasets/BeIR/arguana) |
| BRIGHT Biology | [BRIGHT benchmark](https://huggingface.co/datasets/xlangai/BRIGHT) |
| SciFact | [BEIR distribution](https://huggingface.co/datasets/BeIR/scifact) |

For archived comparisons, use the precision and numerical-library settings in the study instructions. Ranking scores close to a tie can change order across BLAS implementations. An interrupted evaluation is an incomplete run and must be resumed or reported separately.
