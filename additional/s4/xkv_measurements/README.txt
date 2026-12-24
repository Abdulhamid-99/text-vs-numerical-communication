XKV transfer comparison

The 64 private question-answering families are the original study's test cases. This is
a post-review secondary comparison on the Qwen3-0.6B model, with a public third-party
XKV implementation and a translator trained on HotpotQA-bridge. The original XKV paper
shares the question with both agents. Our sender sees only the synthetic directory,
while our receiver holds the query and the registry. The same boundary applies to text.
The numerical path reads the sender context directly. The text sender generates a UTF-8
message. The base model and greedy receiver settings are the same in both conditions.
A canonical-text diagnostic passes the original directory exactly. A no-message
diagnostic leaves the receiver with its own query and registry.

Run "python replay_compact.py" after extracting this archive. It needs only standard
Python 3.10 or newer. It verifies file hashes, reconstructs every text frame, checks
the numerical framing and declared tensor lengths, recomputes the private join in each
world, re-scores the unedited responses, and reproduces original, alternate and joint
success, message sizes and admission under the original Qwen QA Low cap. A family
follows jointly when both mutually exclusive target codes are identified in their
respective worlds while the receiver's local information stays fixed.

The compact package includes measured numerical packet hashes, their original headers
and actual file lengths. It omits the numerical float buffers and model weights.
The full-run verification separately checked SHA-256 of every local packet file,
decoded every saved continuation and reassessed answers without the production scorer.
Every numerical receiver cache was checked against the intact trained translator at
run time. No-message responses and task errors are retained.

The numerical packets cross after the learned sender pooler, before the layer map.
Both pooled float32 arrays and the eight-byte outer frame plus safetensors header are
counted. This is the cost for one concrete, bit-exact distributed split; further
compression or algebraic repartitioning was not measured. The setup excludes the
shared base model and translator weights from recurring message bytes.

protocol.json lists full code/model/translator identifiers. method_coverage.md explains
the relationships to the other methods in the submitted Table 1. run_panel.py records
the exact neural harness and full-data scorer. Its historical directory layout and
external model dependencies are needed only when rerunning inference, not for the
standalone replay. The package claims neither the XKV authors' original scores nor a
comparison between the original 7B/8B models and this small 0.6B model.
