---
name: bisindo-ml-troubleshooting
description: >
  Complex diagnostic and remediation protocol for troubleshooting sign-to-text
  (BISINDO) machine learning models in the VOKSYA web prototype when letter/word
  accuracy plateaus, fails on live camera streams, suffers data leakage, or
  misses real-time latency budgets.
metadata:
  domain: voksya-sign-to-text
  scope: troubleshooting-only
  format: skill-md
---

# BISINDO ML Troubleshooting Skill (VOKSYA)

## Objective

Diagnose and resolve failure modes in BISINDO sign-to-text pipelines (static alphabets vs. dynamic words/phrases) without altering unrelated documentation, scope narratives, or paper sections.

## Operating Constraints

- Treat `100%` live accuracy as an invalid diagnostic goal; target reproducible *unseen-subject* generalization, bounded *confusion*, and deterministic *latency* budgets.
- Never apply fixes blindly across the entire pipeline before isolating the failing stage.
- Preserve domain semantics: forbid horizontal-flip augmentation unless explicitly verified against BISINDO handedness/meaning rules.
- Record every hypothesis, intervention, metric delta, and rollback state before moving to the next tier.

## Failure Taxonomy & Triage Matrix

| Symptom ID | Observable Symptom | Primary Suspect Stage | First Isolation Check |
| :--- | :--- | :--- | :--- |
| `F-LEAK` | Near-perfect validation score (>98%) that collapses in live/unseen testing | Dataset split & leakage | Re-split strictly by `signer_id` / `session_id` |
| `F-FEAT` | High variance across distance, lighting, or camera angle | Feature normalization & occlusion | Inspect raw vs. wrist/scale-normalized landmarks |
| `F-SEQ` | Static letters pass, dynamic words fail or lag | Temporal windowing & alignment | Check frame rate, `T` sequence length, and padding masks |
| `F-CONF` | Specific pairs of letters/words repeatedly swap | Class separability & label noise | Extract top-k confusion pairs and inspect raw samples |
| `F-SHIFT` | Offline clip metrics are good, streaming output flickers/triggers late | Post-processing & state machine | Log `confidence`, `debounce`, and `cooldown` per frame |
| `F-LAT` | Missed frames, audio/video desync, or browser UI freezes | Runtime & transport bottleneck | Profile $t_{\text{capture}}$, $t_{\text{landmark}}$, $t_{\text{infer}}$, $t_{\text{ui}}$ |

## Execution Protocol

### Phase 1: Baseline Integrity & Leakage Quarantine (`F-LEAK`)

1. Audit sample grouping: verify zero overlap of `signer_id`, `recording_device`, `background_id`, and `session_id` between train, validation, and test partitions.
2. Run a label-shuffling sanity check: train briefly on permuted labels; if validation beats chance materially, fix data-loader indexing or leakage before tuning models.
3. Run a single-batch/tiny-subset overfit check: verify loss drops smoothly toward zero; if not, inspect coordinate units, NaN/Inf values, loss masking, or learning-rate scale.

### Phase 2: Feature & Geometry Remediation (`F-FEAT`)

1. Audit missing/occluded keypoints: separate true missing detections from zero-filled coordinates using explicit visibility/validity masks or bounded interpolation.
2. Enforce invariance transforms:
   - Translate coordinates relative to anchor joint (e.g., wrist/palm reference).
   - Scale by invariant anatomical distance (e.g., wrist-to-middle-MCP or bounding diagonal).
   - Check handedness consistency; quarantine `horizontal_flip` if it flips dominant-hand semantics.
3. Separate static vs. dynamic models if a single classifier is forced to mix pose snapshots and motion trajectories.

### Phase 3: Label Noise & Confusion Pair Resolution (`F-CONF`)

1. Compute normalized confusion matrix and rank off-diagonal pairs `(true_y, pred_y)` by mass.
2. Inspect the top 5 confused pairs visually (both landmark overlays and source frames) for:
   - Mislabeling or inconsistent sign variants (regional/dialectal BISINDO differences).
   - Severe class imbalance (apply class weights or focal/sampler adjustments strictly inside training folds).
   - Ambiguous boundaries in dynamic clips (trim pre-stroke/post-stroke idle frames).
3. Apply targeted remediation: collect/augment hard negatives specifically for the confused pairs; re-verify *macro-F1* and *per-class recall* rather than overall accuracy alone.

### Phase 4: Temporal Segmentation & Streaming Stabilization (`F-SEQ`, `F-SHIFT`)

1. Audit temporal sampling: confirm training `fps`, `stride`, and window duration match live camera extraction.
2. Tune streaming state-machine parameters on recorded live-like sessions (not trimmed offline clips):
   - `window_size` and `hop_stride` for motion coverage.
   - `confidence_threshold` to suppress low-certainty frames.
   - `debounce_k` (consecutive matching predictions) and `cooldown_ms` to block transition ghosting.
3. Add an explicit `UNKNOWN / OOV / IDLE` rejection path so out-of-vocabulary or resting hands do not force false word emissions.

### Phase 5: Latency Bottleneck Elimination (`F-LAT`)

1. Instrument end-to-end timing per frame/window:
   $$\Delta t_{\text{total}} = t_{\text{capture}} + t_{\text{landmark}} + t_{\text{infer}} + t_{\text{ui}}$$
2. Report both median (`p50`) and tail (`p95`/`p99`) latency; identify the dominant contributor before changing model weights.
3. Apply stage-targeted fixes:
   - If $t_{\text{capture}} + t_{\text{landmark}}$ dominates: lower input resolution/FPS, drop redundant auxiliary keypoints, or run landmark extraction client-side.
   - If $t_{\text{infer}}$ dominates: prune sequence length, switch to lighter temporal blocks (e.g., depthwise 1D-CNN/GRU), batch-align inference cadence, or quantize/export runtime artifacts.
   - If $t_{\text{ui}}$ dominates: decouple rendering from inference threads and throttle DOM/caption updates.

## Escalation & Stop Conditions

- **Stop & re-collect data** if inter-annotator/signer agreement is low or key landmarks are missing >30% of active frames under normal classroom lighting.
- **Rollback immediately** any augmentation, architecture change, or quantization pass that lowers `unseen_macro_f1` while failing to improve `p95_latency` or stability metrics.
- **Document as scope limitation** rather than masking failures when OOV vocabulary or extreme occlusion exceeds the validated dataset envelope.

## Required Diagnostic Output Format

When reporting a troubleshooting run, output only structured evidence:

- `failing_stage`: `data | features | model | postproc | runtime`
- `root_cause`: concise mechanism verified by artifact/metric
- `change_applied`: exact parameter, split, or pipeline edit
- `before_after`: `unseen_acc`, `macro_f1`, `top_confusion_pair`, `p50_ms`, `p95_ms`
- `next_gate`: single next verification step or stop condition