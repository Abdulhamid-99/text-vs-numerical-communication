# Rerunning the v2 experiments

Start in a fresh checkout. The tag fixes the code, inputs and tables together. Each section below starts at the repository root. In a shell, run the commands in order and stop if one fails.

~~~sh
git clone --branch v2 --single-branch https://github.com/Abdulhamid-99/text-vs-numerical-communication.git
cd text-vs-numerical-communication
~~~

| What to repeat | Required inputs | Where to start |
| --- | --- | --- |
| All original and additional tables from the distributed records | Checkout and CPU | [Offline verification](#offline-verification) |
| Five Llama QA PCA fits from recorded arrays | Checkout, CPU and PyTorch | [Refit PCA](#refit-pca) |
| Sign and text retrieval with the second encoder | Public benchmarks, model and tokenizer | [Second encoder](#second-encoder) |
| Query strata and reconstruction errors from source records | Original split, query and ranking directories | [Source record checks](#source-record-checks) |
| Matched precision and adaptive rank | Included packets, two checkpoints, Docker and NVIDIA GPU | [Receiver interventions](#receiver-interventions) |
| Interlat adaptation and C2C component check | Pinned third-party code and checkpoints | [Interlat and C2C](#interlat-and-c2c) |
| XKV transfer | Separate Python environment, pinned translator and base model | [XKV](#xkv) |
| Constrained navigation and calibration generation | Public v1 packets, model cache and GPU image | [Calibration and JSON](#calibration-and-json) |
| Calibration errors from raw tensors for all four model and task pairs | Sealed baseline output and canonical captures | [Raw activation analysis](#raw-activation-analysis) |

Use a new output directory for every independent run. The scripts use assertions for integrity checks. Leave Python optimizations off and keep `PYTHONOPTIMIZE` unset. Never count an interrupted or invalid run as a zero. The [results index](README.md) links the archived comparison for each run.

## Offline verification

Use Python 3.12 or 3.13 in a fresh virtual environment. Activate it before installing the dependencies. The first two lines below are for a POSIX shell. On Windows, run `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
python -B verify.py
~~~

The final line on success is `All offline checks completed.` This covers S1 through S5 and the original state and retrieval checks. For just the additions, use the following commands.

~~~sh
python -B additional/verify.py --keep runs/analysis
python -B additional/test_replay.py
~~~

The first command checks both ZIPs, the package manifests and the copies on GitHub, then recalculates the results. It writes the seven S4 packages to `runs/analysis/s4/` and the S5 analyses to `runs/analysis/s5/`. Omit `--keep runs/analysis` for automatic cleanup. The tests exercise damaged inputs, missing or repeated records and the grid grammar on disposable copies. For exact numeric comparisons, keep the pinned NumPy and SciPy versions.

Alternatively, build the CPU image once and run it offline.

~~~sh
docker build --platform linux/amd64 -f Dockerfile.replay -t paper-cpu-replay:v2 .
docker run --rm --network none paper-cpu-replay:v2
~~~

The checkout includes the same two public ZIP files as the [v2 release](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/tag/v2). For a standalone download, put both ZIPs and `SHA256SUMS.txt` in one folder and run `sha256sum -c SHA256SUMS.txt` there. In PowerShell, compare the output of `Get-FileHash -Algorithm SHA256 -Path .\Supplement_S*.zip` with that file. The full checker uses the checkout.

## Refit PCA

In the offline environment, add PyTorch. The five CPU fits use the canonical calibration and held-out Llama QA activation arrays in S5. The check compares all 320 family measurements with the archived CSV. It does not generate new language model responses.

~~~sh
python -m pip install torch==2.10.0
python -B additional/verify.py --refit
~~~

See the [family splits and errors](s5/fit_sensitivity/README.md). The full fit uses 32 families. Each reduced fit omits one group of eight.

## Second encoder

Use a separate Python 3.13 environment. Allow network access for the first download or supply the pinned files described in the [input guide](s4/second_encoder_measurements/README.md). The retrieval code in v2 is unchanged from the [reference revision](https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/67d48b831f5488c86ae36a8fc97a7939dbc5fe73/retrieval).

~~~sh
python -m pip install -r additional/s4/second_encoder_measurements/requirements.txt
python -B additional/s4/second_encoder_measurements/rerun_public.py --repository . --cache runs/source-cache --output runs/second-encoder
~~~

A complete `runs/second-encoder/replay_receipt.json` covers 989 ArguAna, 103 BRIGHT Biology and 300 SciFact queries. There are three packets and four ordered top-ten lists per query. Check all three domains for an empty `mismatches` list and the final success message. A receipt written partway through a run is incomplete.

## Source record checks

The offline verifier already reproduces the [stratified results](s4/offline_measurements/retrieval_strata.csv) and [reconstruction analysis](s4/offline_measurements/pca_summary.csv) from the release measurements. For a separate check from original rankings, packet lengths and judgments, supply the source directories matching the [input inventory](s4/offline_measurements/run_receipt.json). The compact CSV files omit the benchmark text.

Use absolute paths for the two source directories. `ARGUANA` contains `data/queries.jsonl` and `run_merged_cached_len_v2/`. `TRANSFERS` contains the `bright_replication/`, `scifact_replication/` and `policy_cached_len_v2/` directories. The two scripts take different names for the transfer argument. Run both from the repository root.

~~~sh
python -B additional/s4/offline_measurements/analyze.py --code . --arguana ARGUANA --transfers TRANSFERS --output runs/source-checks
python -B additional/s4/offline_measurements/verify_offline.py --code . --arguana ARGUANA --transfer TRANSFERS --output runs/source-checks --compare
~~~

Compare the six CSV files, `run_receipt.json` and `verification.json` under `runs/source-checks/` with the [published files](s4/offline_measurements/). The independent check covers 256 family and model pairs and 2,784 rankings and packet lengths.

## Receiver interventions

Use the replay environment on the host. The GPU container needs Docker with NVIDIA support. The [state-transfer setup](../state_transfer/README.md) gives the tested hardware, model licenses and download commands. Obtain access to the gated Llama checkpoint first. Replace `PATH_TO_MODEL_HUB` with the local cache containing the pinned Qwen and Llama revisions.

~~~sh
python -B additional/prepare_run.py state runs/state
python -B runs/state/experiments/state/verify_inputs.py
docker build --platform linux/amd64 -t paper-state-repro:cu130 state_transfer
python -B state_transfer/state_study.py verify-cache --cache PATH_TO_MODEL_HUB --image paper-state-repro:cu130
python -B runs/state/experiments/state/launch.py --cache PATH_TO_MODEL_HUB --image paper-state-repro:cu130 --canary-only
python -B runs/state/experiments/state/launch.py --cache PATH_TO_MODEL_HUB --image paper-state-repro:cu130
python -B runs/state/experiments/state/analyze.py qwen llama
python -B additional/compare_run.py state runs/state
~~~

Each model must first reproduce two control responses, including the token IDs, answer and packet length. The main run makes 256 matched-precision calls and 72 adaptive-rank calls. The other 184 adaptive packets are identical to the original PCA packets and retain the observed replies. The preflight checker validates all 516 input records, including the four controls. The receiver runs offline and sees its own view and packet. Grading uses the held-out worlds on the host.

The last command compares `summary.json`, `paired_contrasts.json` and `paired_families.csv` under `runs/state/experiments/state/outputs_v1/{qwen,llama}/` with [Qwen](s4/state_measurements/qwen/) and [Llama](s4/state_measurements/llama/). The directory name `outputs_v1` is part of the original intervention script. A new run can differ across devices and library builds. Keep its output separate.

To regenerate the sender packets themselves, see [packet preparation](s4/state_gpu_methods/README.txt). It requires the original sealed sender captures. All receiver inputs above are included.

## Interlat and C2C

Use Python 3.13 on CPU and install Git. The [method notes](s4/interlat_measurements/experiments/interlat/COMPARISON_NOTES.txt) identify the third-party actor and the limits of its provenance. Review those sources and their terms before running them. The example includes the optional C2C weights and component check.

~~~sh
python -m pip install torch==2.10.0 transformers==4.56.0 numpy==2.3.5 scipy==1.18.1 huggingface-hub==0.34.4 PyYAML==6.0.2
python -B additional/prepare_run.py interlat runs/interlat
cd runs/interlat/experiments/interlat
python -B restore_models.py --c2c-check
python -B run_qa.py sender --batch 4
python -B run_qa.py receiver --families 2 --batch 4
python -B run_qa.py receiver --batch 4
python -B run_qa.py analyze
python -B oracle_text_diagnostic.py prepare
python -B oracle_text_diagnostic.py infer
python -B oracle_text_diagnostic.py evaluate
python -B validate_comparison.py
python -B c2c_component_check.py
cd ../../../..
python -B additional/compare_run.py interlat runs/interlat
python -B additional/compare_run.py c2c runs/interlat
~~~

The short receiver run checks the first two families. The complete run must cover 64 families in both worlds. Compare `qa_heldout/summary.json`, `oracle_summary.json`, `intervals.json` and `episode_measurements.csv` with the [reference files](s4/interlat_measurements/experiments/interlat/qa_heldout/). The [C2C check](s4/interlat_measurements/experiments/interlat/c2c_smoke/result.json) records whether the projector accepts each cache shape. It provides no QA score.

## XKV

Use a separate Python 3.14 environment. This run used the CPU build of PyTorch 2.13.0 and Transformers 5.16.1. The script imports the translator code from the local `kvloom/src` directory. Check the source and model revisions against [protocol.json](s4/xkv_measurements/protocol.json) and the translator digest against [identity.json](s4/xkv_measurements/identity.json).

~~~sh
python -m pip install torch==2.13.0 transformers==5.16.1 safetensors==0.8.0 numpy==2.5.5 huggingface-hub==1.33.0
python -B additional/prepare_run.py xkv runs/xkv
cd runs/xkv/experiments/baseline_coverage
git clone https://github.com/batuhanzorbeyzengin/kvloom.git kvloom
git -C kvloom checkout --detach 146ae229d3a1d5f0c2aa972aeb3096cb409b9b09
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir weights/qwen3_0_6b --include "*.json" "*.safetensors" "merges.txt"
hf download batuhanzorbey/kvloom-xkv-translators translators/qwen3-0.6b__qwen3-0.6b__hotpotqa-bridge.pt translators/qwen3-0.6b__qwen3-0.6b__hotpotqa-bridge.pt.json --revision 259e1a4e9502113978c9b4af516f49451c1b8e6c --local-dir weights/translator
python -B run_panel.py prepare
python -B run_panel.py run
python -B run_panel.py score
cd ../../../..
python -B additional/compare_run.py xkv runs/xkv
~~~

Require `results/status.json` to show `completed` and 64 families. Compare `results/summary.json` with the [reference summary](s4/xkv_measurements/summary.json). The harness checks the cached tensors against the intact translator in each of 128 worlds. This is a small-model transfer experiment on the study's synthetic QA inputs.

## Calibration and JSON

For the published tables, use the offline checker above. It starts from [four paired calibration tables and 384 navigation observations](s4/calibration_json_measurements/tables/). The [calibration notes](s4/calibration_json_measurements/README.md) describe the errors, the two decoding modes and which comparisons reuse the original responses.

Use [the original experiment records](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/download/experiment-records-v1/experiment-records.zip) with the GPU image and model cache from the receiver section. Save the ZIP as `runs/experiment-records.zip` after the preparation step below. The command using `curl` does this in a POSIX shell. In Windows PowerShell use `curl.exe`. The checker verifies the ZIP digest before reading any packet.

~~~sh
python -B additional/prepare_run.py calibration runs/calibration
curl -fL -o runs/experiment-records.zip https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/download/experiment-records-v1/experiment-records.zip
python -B additional/public_inputs.py prepare runs/calibration --records runs/experiment-records.zip
python -B runs/calibration/experiments/state/launch_calibration_json.py --image paper-state-repro:cu130 --cache PATH_TO_MODEL_HUB --job qwen_json_text qwen_json_raw qwen_json_pca
python -B additional/public_inputs.py score runs/calibration
~~~

Preparation rebuilds 192 Qwen receiver inputs and 128 sender views. It verifies the seven stage input hashes against [S4 provenance](s4/calibration_json_measurements/provenance.json). Each Docker job mounts only its own role inputs. The score command checks the 12 free-decoding anchors against the original token IDs and regrades both modes using the held-out worlds. It writes `runs/calibration/navigation_comparison.csv` and compares all 384 observations with S4. A mismatch stops the check and leaves the new table available for inspection. The original raw analysis also checked the internal injections and tokenized prompts. Those traces are outside the compact packet release.

To regenerate the calibration messages and their states, use the same prepared directory and both checkpoints.

~~~sh
python -B runs/calibration/experiments/state/launch_calibration_json.py --image paper-state-repro:cu130 --cache PATH_TO_MODEL_HUB --job qwen_calibration_qa qwen_calibration_nav llama_calibration_qa llama_calibration_nav
~~~

## Raw activation analysis

The four calibration error tables require the original canonical and held-out activations when starting from raw tensors. The public archives include the per-family measurements for all four tables, and S5 includes the arrays for the separate Llama QA refit. The [baseline run](../state_transfer/README.md) creates a new `OUTPUT/study` for a separate replication. A new baseline can yield different model responses.

For a full trace-based replication, replace `STUDY` with the directory containing `artifact_manifest.json`, sender captures and the original Qwen channel inputs and responses. `PROBES` contains the canonical calibration captures in `qwen_pca_dev4/` and `llama_pca_dev4/`. If using the development calibration commands in the baseline guide, use those two directory names for the calibration outputs. Install PyTorch as in the PCA section on the host. Use the GPU image and model cache from the receiver section. These commands start a separate run from the repository root.

~~~sh
python -B additional/prepare_run.py calibration runs/raw
python -B runs/raw/experiments/calibration_json/prepare_inputs.py --state runs/raw/code/state_transfer --archive STUDY --output runs/raw/experiments/calibration_json/inputs
python -B runs/raw/experiments/state/launch_calibration_json.py --image paper-state-repro:cu130 --cache PATH_TO_MODEL_HUB --job qwen_calibration_qa qwen_calibration_nav llama_calibration_qa llama_calibration_nav qwen_json_text qwen_json_raw qwen_json_pca
python -B runs/raw/experiments/calibration_json/analyze.py json --state runs/raw/code/state_transfer --archive STUDY --runs runs/raw/experiments/calibration_json/outputs --output runs/raw/tables/json
python -B runs/raw/experiments/calibration_json/analyze.py calibration --threads 3 --model llama --task qa --state runs/raw/code/state_transfer --archive STUDY --canonical PROBES --runs runs/raw/experiments/calibration_json/outputs --output runs/raw/tables/llama_calibration_qa
~~~

Repeat the last command for the other three model and task pairs. Use `qwen` or `llama` for the model and `qa` or `nav` for the task and change the output directory to match. Each pair has 32 independent calibration families and 64 held-out families. Check stage completion and the free-decoding anchors before interpreting the tables. A new fit measures reconstruction error. Receiver success under a newly fitted basis was outside this experiment.

Use `--threads 3` explicitly for the four S4 calibration fits. On the reference CPU with Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0, three threads reproduced all four summary and observation files byte for byte. The original script defaults to four threads, which changed low-order floating-point digits on the same inputs. The separate five-fit S5 study sets its own limit of two threads.

The following two commands check the agreement of the generated and canonical sender states and measure token coverage in the calibration set.

~~~sh
python -B runs/raw/experiments/calibration_json/compare_oracles.py --archive STUDY --output runs/raw/diagnostics/oracle_agreement
python -B runs/raw/experiments/calibration_json/token_coverage.py --state runs/raw/code/state_transfer --archive STUDY --canonical PROBES --output runs/raw/diagnostics/token_coverage
~~~
