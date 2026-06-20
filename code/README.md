# ClaimVision

ClaimVision is an incremental Python 3.12 system for verifying damage claims
from claim conversations, image evidence, evidence requirements, and user
history. The completed pipeline produces the exact CSV contract defined in the
repository's `problem_statement.md`.

## Current status

`SKILL_14` adds source-coordinate alignment across RGB, depth, texture, and edge
grids, conservative consensus scoring, typed candidate patterns, and connected
multimodal regions. Later skills add LangGraph orchestration, retrieval, Gemini
integration, checkpointing, and evaluation.

## Layout

```text
code/
|-- claimvision/
|   |-- agent/tools/       # LangGraph orchestration and tools
|   |-- api/               # External model providers
|   |-- learning/          # Controlled knowledge acquisition
|   |-- memory/            # Resource and buffer ownership
|   |-- pipeline/          # Validation, checkpoints, processing
|   |-- preprocessor/      # Media decoding and metadata
|   |-- rag/               # ChromaDB retrieval
|   `-- vision/            # Local visual signals
|-- evaluation/main.py     # Evaluation entry point
|-- tests/                 # Automated verification
|-- main.py                # Submission entry point
|-- Makefile
`-- requirements.txt
```

## Setup

Python 3.12.13 is the supported runtime. From this directory:

```bash
make install
```

Add the Gemini token only to `.env`:

```dotenv
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash
```

All supported overrides are documented in `.env.example`. Relative paths are
resolved against the repository root, so commands behave consistently from any
working directory. `dataset/output.csv` remains the provided template; the
submission target defaults to root-level `output.csv`.

The `.env` file, caches, checkpoints, model weights, and generated outputs are
ignored by Git. The application must never print or log the token.

## Local depth model

Depth inference uses the quantized ONNX Community conversion of
Depth-Anything-V2-Small on CPU. The repository revision, filename, byte size,
and SHA-256 digest are pinned in `claimvision/config.py`; every local or newly
downloaded artifact is verified before ONNX Runtime opens it. Set up the model
ahead of an offline run with:

```bash
.venv/bin/hf download onnx-community/depth-anything-v2-small \
  onnx/model_quantized.onnx --revision \
  64fe43eba7f8a384b02fe3fadaa26cbba35548d8 \
  --local-dir models/depth-anything-v2-small
```

## Commands

```bash
make run       # Run the claim pipeline entry point
make eval      # Evaluate against dataset/sample_claims.csv
make test      # Run automated tests
make lint      # Run Ruff checks
make typecheck # Run strict mypy checks
```

At the scaffold stage, `make run` and `make eval` report their current
availability without accessing the network or dataset. Their full behavior is
introduced by `SKILL_30` and `SKILL_31` respectively.

## Data contract

Input datasets remain in the repository-level `dataset/` directory. Runtime
code resolves those paths from the project root rather than the caller's
working directory. Final output must contain one row per input claim and the 14
columns in the exact order required by `problem_statement.md`.

## Implementation status

SKILL_15 defines a bounded LangGraph `ClaimState`. External claim, history,
requirement, interpretation, and decision values use frozen Pydantic models;
runtime evidence records are frozen slotted dataclasses. Parallel reducers
merge by stable identity, preserve deterministic order, and reject conflicting
vision results instead of applying silent last-write-wins behavior. State never
retains decoded image arrays, and checkpoint validation rejects traversal paths,
cross-user history, unknown image references, and unsupported schema versions.

SKILL_16 adds callable LangGraph tools for vision, evidence requirements, user
history, and RAG. Vision work is serialized behind a lock, owns and closes the
depth session, confines media paths, streams video frames one at a time, and
retains only the strongest frame's structured signals. Reference CSVs are read
with strict schemas and hard size/row limits. RAG uses an injected typed
retriever so ChromaDB integration can be added in SKILL_21 without coupling the
agent to an unfinished backend or allowing implicit network access.

SKILL_17 adds a deterministic conditional-edge router with closed node targets,
auditable reason codes, stage-based checkpoint resume, configurable confidence
thresholds, bounded iteration/reflection loops, and mandatory review of critical
risk flags. Missing or malformed decisions and exhausted uncertainty route to a
conservative fallback; terminal states route directly to LangGraph `END`.

SKILL_18 adds deterministic XML-tagged prompts for claim interpretation,
decision reasoning, and reflection. Untrusted claim, retrieval, and evidence
text is canonical JSON with escaped XML delimiters; message history is excluded,
output vocabularies are explicit, and prompts are rejected before an API call if
validated state exceeds the configured count or character budget.

SKILL_19 compiles the complete resumable LangGraph around one validated dispatch
node. Stage-owning nodes sanitize borrowed tool updates, parse model JSON into
strict schemas, preserve deterministic risk flags, bound reflection loops, and
emit an output-ready conservative fallback. The graph does not own or close its
injected model and vision resources; the runner retains lifecycle ownership.

SKILL_20 indexes the labeled sample cases into a telemetry-disabled local Chroma
collection. It uses deterministic signed feature hashing instead of an implicit
model download, validates all CSV rows before writing, excludes claimant IDs and
image paths, upserts in bounded batches, removes stale IDs, verifies collection
schema, and owns the persistent client through an idempotent context manager.

SKILL_21 retrieves same-object examples through the identical local embedding
schema and an exact Chroma metadata filter. It validates RagTool JSON before
querying, rejects malformed store results, converts cosine distance into bounded
similarity, returns deterministic typed records, disables telemetry, and owns
the persistent client with explicit idempotent cleanup.

SKILL_22 adds bounded public-web research through DuckDuckGo HTML. It permits
only HTTPS destinations resolving exclusively to public addresses, revalidates
redirects, obeys robots.txt with fail-closed errors, rate-limits each host,
streams at most 1 MiB, strips active and navigational HTML, and labels extracted
knowledge as untrusted. The client disables environment proxies and owns all
sockets and bounded host caches through an idempotent context manager.

## Resource policy

- Decode and process one image at a time.
- Keep each transient image or feature buffer below 50 MB.
- Store decoded images as `numpy.uint8`; depth output may use `float32`.
- Load model weights under a separate process-RSS guardrail.
- Own files, images, network responses, and model sessions through context
  managers or explicit lifecycle objects.

## Secrets and cost

Gemini calls use environment variables, disk caching, validation, throttling,
and bounded retries. There is no paid fallback: processing stops with an
actionable error if an available quota cannot serve the request.
