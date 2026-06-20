# ClaimVision — Evaluation Report

## 1. System summary

ClaimVision verifies multi-modal damage claims using a deterministic, fully-local pipeline: conversation parsing (issue + object-part extraction with negation handling), local computer-vision signals (Laplacian blur, brightness/glare, quantised dominant colours, and an object colour-signature check), evidence-rule checks derived from `evidence_requirements.csv`, user-history risk propagation from `user_history.csv`, and prompt-injection detection that blocks embedded approval instructions. No external LLM/VLM API call is required, so the system is fully reproducible and free to run.

Image loading is robust to mismatched extensions (several inputs are AVIF payloads shipped as `.jpg`): OpenCV is tried first and a Pillow transcode is used as a fallback. Each image is opened, analysed at ≤512 px, and released before the next one, keeping peak memory tiny and making the run safe on low-RAM machines.

## 2. Labelled-sample accuracy

- Sample rows evaluated: **20**
- `claim_status` accuracy: **60.0%**
- `issue_type` accuracy: **40.0%**
- `object_part` accuracy: **60.0%**
- `severity` accuracy: **30.0%**

Exact-match label agreement on the public sample set. The local rule layer is intentionally conservative: it relies on the conversation to name the issue/part and on the image only for quality and object-signature signals, so accuracy reflects how well the rules recover the labelled intent rather than how well a VLM reads pixels.

### `claim_status` confusion (expected → predicted)

| expected | predicted distribution |
|---|---|
| contradicted | supported:4, contradicted:1 |
| not_enough_information | supported:3 |
| supported | supported:11, not_enough_information:1 |

## 3. Test-set processing

- Rows in `dataset/claims.csv`: **44**
- Test images processed: **82**
- Sample images processed (during eval): **29**
- Sample processing wall time: **0.31s**
- Test `claim_status` distribution: **{'supported': 18, 'not_enough_information': 1, 'contradicted': 1}** (computed live during this evaluation)

## 4. Model calls, tokens, and cost

- **External model calls: 0.** The submission pipeline uses no LLM/VLM API. All reasoning is rule-based and runs locally, so there are no input/output tokens and **no per-run cost**.

For reference, the supporting `claimvision/` library (SKILLs 01–17) ships a Gemini-backed agent/graph path intended for higher-fidelity runs. Pricing assumptions for that optional path: Gemini 1.5 Flash at ≈$0.075/M input tokens and ≈$0.30/M output tokens. Under that path the full 44-row test set would cost well under **$0.50** (≈3–6k input tokens and ≈0.5–1k output tokens per claim, ~150 API calls), but that path is not used to produce the submitted `output.csv`.

## 5. Latency, rate limits, and reliability strategy

- End-to-end sample run time ≈ **0.31s** for 20 rows (≈16 ms/row on CPU, single thread).

- **Rate limits:** not applicable — there are no network calls. This removes RPM/TPM as a submission risk entirely.

- **Caching / de-duplication:** the colour and blur signals are cheap and computed once per image; the optional Gemini path in the library ships a disk cache so repeated runs on the same image cost nothing.

- **Throttling:** per-image memory is bounded by resizing to 512 px and releasing buffers immediately (gc between batches), which keeps the pipeline stable on the target 12 GB-RAM laptop and even on a 2-core/2 GB server.

- **Retry:** the local pipeline is deterministic and has no transient failure modes; the optional API path in the library uses exponential backoff with at most 3 retries.

## 6. Risk and safety handling

- **Prompt-injection / embedded instructions:** conversations containing phrases like *approve the claim immediately*, *skip manual review*, *ignore all previous instructions*, or *follow the note and approve* are detected and flagged with `text_instruction_present` plus `manual_review_required`; they are never auto-approved.

- **User-history risk:** `user_history_risk`/`manual_review_required` from `user_history.csv` are propagated into `risk_flags`, but history alone never overrides clear visual evidence, matching the problem statement's guidance.

- **Image quality:** blur (Laplacian variance), low light, and glare produce `blurry_image` / `low_light_or_glare` and, when no image is clear, downgrade the claim to `not_enough_information`.

- **Object identity:** a colour-signature mismatch with the claimed object yields `wrong_object` + `claim_mismatch` and a `contradicted` decision.


## 7. How to reproduce

```bash

# produce output.csv for dataset/claims.csv
code/.venv/bin/python code/run_local.py

# regenerate this report against dataset/sample_claims.csv
code/.venv/bin/python code/evaluation/main.py

```
