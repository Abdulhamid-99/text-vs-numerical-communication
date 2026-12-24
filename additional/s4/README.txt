Supplement S4. Additional experiments and analyses
Text and Numerical Representations Under Shared Communication Budgets

These studies were designed after the original results were available. Their
intervals are descriptive. The 16 prespecified state-transfer comparisons
and the original ArguAna primary contrast are reported in the manuscript
and Supplements S1 to S3.

state_measurements.zip
Matched coefficient precision and budget-adaptive PCA rank. The per-family
records distinguish newly evaluated packets, identical reused packets and
the no-message outcome used when admission was blocked. Complete packet
sizes and task outcomes refer to the same frozen families as the original
QA and navigation experiments.

state_gpu_methods.zip
Includes the 516 serialised inputs to the matched-precision, adaptive-rank
and control arms, the receiver-only views, Docker run instructions and the
scripts that verify packet contents. Re-evaluating the receivers from these
inputs does not require the original sender activations.

calibration_json_measurements.zip
Calibration-message source and Qwen navigation decoding. The reconstruction
analysis fits PCA on independent calibration families and evaluates both
bases on the same held-out message spans. The decoding analysis compares
fixed packets under free and constrained output generation. Distinct
endpoints report well-formed maps, successful routes and strict task success.

offline_measurements.zip
Family-level PCA reconstruction error and recipient outcomes; paired
retrieval contrasts by query length, lexical specificity and full-text
packet fit. The package gives the strata, cluster counts, uncertainty,
measurement files and CPU reproduction commands.

second_encoder_measurements.zip
Second-encoder retrieval at 256 and 384 dimensions under the original
64-byte cap. It includes a compact anonymous measurement file, paired
encoder contrasts, input/model revisions, a results verifier and a public
input rerun procedure. The text packets are the original selected packets.

interlat_measurements.zip
Transfer of Interlat's first-stage interface to the private QA task using a
third-party trained actor and the published attention/projection code. The
paired generated text and numerical messages used the same sender generation
and receiver. The package also documents a separate compatibility test of a
published C2C fuser. That diagnostic produced no private-task accuracy score.

xkv_measurements.zip
Transfer of a third-party XKV implementation and trained translator to the
same private QA families using Qwen3-0.6B. The reported payload is for
the implemented serialization and placement of the translator. Training
domain, checkpoint and sender access differ from the original XKV study.

Each package includes its own verification instructions. The distribution
does not bundle language-model or embedding weights. See the component
files for the upstream model revisions, attribution and data terms.
