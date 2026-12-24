GPU methods for the precision and adaptive PCA revision

This supplement contains the exact packets used for new recipient calls,
both synthetic recipient-only input manifests, and the intervention code.
The compact companion state_measurements.zip independently verifies the
per-family analysis on CPU. Keep all files in their extracted locations.
Run commands below from the directory containing this README.

1. Obtain the public study runtime beside the experiments/ directory:

  git clone https://github.com/Abdulhamid-99/text-vs-numerical-communication.git code
  git -C code checkout 5cb90de4958bd5ebc566ee408f74394e1799b4c3
  python -B code/state_transfer/state_study.py verify
  python -m pip install -r code/requirements-replay.txt
  python -B experiments/state/verify_inputs.py

2. Obtain both checkpoints and tokenizers under their upstream licenses
   using the exact revisions and commands in code/state_transfer/README.md.
   PATH_TO_MODEL_HUB is the absolute path containing both models--*
   folders. Docker must support Linux containers and an NVIDIA GPU. The
   original reference machine used a 16 GB RTX 5080 and CUDA 13.0.

  docker build --platform linux/amd64 -t paper-state-repro:cu130 code/state_transfer
  python -B code/state_transfer/state_study.py verify-cache --cache PATH_TO_MODEL_HUB --image paper-state-repro:cu130

3. Run the exact archived control packets first. Each model's two
   recipient continuations must match historical token IDs, answers and
   wire cost. Launch resolves the installed image to its immutable digest
   and records the installed and historical identities independently.

  python -B experiments/state/launch.py --cache PATH_TO_MODEL_HUB --image paper-state-repro:cu130 --canary-only
  python -B experiments/state/launch.py --cache PATH_TO_MODEL_HUB --image paper-state-repro:cu130
  python -B experiments/state/analyze.py qwen llama

The two-model main run makes 256 precision-matched and 72 reduced-rank
recipient calls. Another 184 adaptive packets match the archived packet
byte-for-byte and reuse the corresponding observed response. The two
canaries per model are separate calls. A changed image, checkpoint or
hardware can affect outputs. A failed control stops that comparison.
The capsule contains the author's revision scripts and uses the public
study's frozen runtime, independent grading worlds, original scored
responses and four public basis files. It contains no platform credentials
or model weights. The language models retain their upstream licenses.

4. Optional: regenerate all packets from the sender's original float32
   captures. This step needs the complete sealed original-run directory
   with artifact_manifest.json, input_receipt.json, source tensors and
   receiver packet files. The compact public packet-trace release alone
   does not include those original tensors. Supply an empty new output
   directory name other than inputs_v1 so the distributed packets remain
   available for comparison:

  python -B experiments/state/prepare.py SEALED_ORIGINAL_STUDY regenerated_inputs

The historic input receipt must bind the published protocol digest. Before
constructing alternate packets the script reproduces every original
rank-512 PCA packet from the captured floats, then checks each generated
packet's wire length and cap. A fresh run with another image or sources
would be a separate replication and would need its own baseline analysis.
The packets included here support direct repetition of the new receiver
interventions without those original source tensors.
