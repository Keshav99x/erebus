# Architecture

The core flow is:

```text
local image views -> detector -> reference-image detections
  -> sender-local packet selection -> binary encoding
  -> synthetic delivery/deadline filter -> receiver decoding
  -> class-aware duplicate suppression -> evaluator
```

## Modules

| Module | Responsibility |
| --- | --- |
| `erebus/cli.py` | Explicit command parsing and workflow dispatch. |
| `erebus/runtime.py` | Workspace paths, fresh runs, environment records and device checks. |
| `erebus/data.py` | Source adapters, geometry repair, grouped splits, hashes and auditing. |
| `erebus/model.py` | Inference, training, detector evaluation and checkpoint lineage. |
| `erebus/selection.py` | Separate training-image acquisition policies using a label-free pool. |
| `cooperative/views.py` | Known crop geometry and reference-pixel coordinates. |
| `cooperative/messages.py` | Versioned binary packet validation and serialization. |
| `cooperative/policies.py` | Byte-capped random, confidence-first and local diversity ranking. |
| `cooperative/channel.py` | Pure seeded synthetic packet erasure/delay decisions. |
| `cooperative/replay.py` | Receiver isolation: local observations plus delivered packets only. |
| `cooperative/fusion.py` | Deterministic class-aware suppression with provenance. |
| `cooperative/evaluation.py` | Fixed-threshold, correct-class matching in full/overlap scopes. |
| `cooperative/*runner.py` | Cache/provenance validation, reproducible experiment orchestration. |

## Information boundaries

Selection receives the sender's predictions, not evaluator annotations or free recipient knowledge. Binary records contain sender-local IDs, predicted class, confidence and reference-image boxes. Headers include routing, scene/crop geometry, sequence and timestamp metadata. The codec uses a 38-byte header and 25-byte records; finite detection messages require at least 63 bytes. Budgets include headers and apply per directed sender-to-receiver link.

The channel reuses frozen packet choices. It records attempted, lost, late, on-time and physically arrived bytes separately. Attempted equals lost plus late plus on-time; arrived equals late plus on-time. Empty links are not transmissions. Arrival at the deadline is accepted; later arrival is excluded before fusion. Current scenes have one send at time zero and no queue, retries, ACKs, motion or cross-frame state. Delay and loss do not depend on packet length; this is not a physical bandwidth/serialization model.

Class-aware fusion retains the highest-confidence representative among overlapping same-class predictions and preserves source IDs. It does not average confidence or assume observations are independent. Real camera pose uncertainty, parallax, depth and metric object localization are outside the current image-plane proxy.

## Evaluation and reproducibility

Cooperative counts use a fixed confidence cutoff and one-to-one correct-class IoU matching, separately for all observable targets and the overlap region. These counts differ from AP. Channel seeds pair link conditions across policies; random selection seeds are a separate factor. Rotated receiver roles are correlated observations, not independent scene replicas.

Runners validate completed input records, hashes, scene membership, image geometry and checkpoint lineage. Policy choices and delivery journals are frozen before evaluator annotations are opened. Independent scripts reconstruct packets, link outcomes, fusion and counts. Generated evidence remains local and is not part of this code-only repository.
