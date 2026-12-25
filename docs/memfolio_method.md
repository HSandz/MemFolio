# MemFolio method reference

`memfolio` is a standalone `BaseAgent` implementation that keeps immutable
conversation episodes alongside compact, versioned semantic claims. Repeated
claims share evidence references; later changes create superseded versions and
unresolved contradictions remain contested. Retrieval independently searches
claims, episode summaries, and immutable archived turns, fuses ranks, and
selects a small top-k/MMR evidence set. Optional typed PPR is query-only and
does not alter snapshots.

Claim self-references are resolved from cited source turns, so alternating
named speakers remain separate subject namespaces. Repeating an older
superseded value creates a new version and never reactivates the historical
node. `SUPERSEDE`, `REFINE`, and `CONFLICT` may target only active or contested
claims; historical versions are excluded before classification, so a new claim
with no active/contested compatible target is recorded as `NEW`. Evidence
references and claim/episode graph edges are maintained through one store
operation.

LLM-proposed subject IDs are checked against source speakers and the visible
conversation scope; ambiguous multi-speaker self-references are discarded.
State claims carry a value-independent `state_slot` (for example,
`residence_location`) as internal compiler metadata. It is kept out of claim
retrieval text and final answer context; slot-only naturalized labels are used
for compiler matching. Only active or contested same-subject claims with an
exact slot match or slot cosine similarity at least
`state_candidate_min_similarity` are sent to the update classifier.
Superseded/refined versions remain history, not mutation targets.

Canonical subjects are derived from visible scope, participants, and cited turns.
In primary-user scope, unrecognized attribute-like subjects resolve to
`primary_user`; `speaker:<name>` is emitted only for a visible participant.
Generic consultations remain `general_non_personal`, and third-party scopes stay
isolated. Claims must cite valid source turn IDs; model-facing wrappers are
resolved only when they map deterministically to an existing visible ID (exact
matches always win). Independently valid claims and the episode archive are
retained when another claim is malformed or ungrounded.
Grounding-only repair must preserve the claim's normalized semantic fingerprint
(subject, subject ID, predicate, value, qualifiers, polarity, modality,
persistence, state slot, and valid-time fields); only provenance may change.
Candidates that alter this fingerprint are rejected and counted separately from
ordinary unresolved grounding failures. Schema-invalid claims retain the bounded
conservative repair path but cannot introduce unrelated claims.
Turn IDs are canonical strings throughout prompts, validation, and persisted
evidence (for example, numeric `0` becomes `"0"`); equivalent JSON
representations do not trigger repair. Duplicate canonical IDs within a session
are deterministically namespaced. Build telemetry exposes allowed IDs, capped
invalid-ID samples, normalized presentation-reference counts, claim-level
grounding failures, preserved-valid-claim counts, repair outcomes, and claim-limit
overflow counts.
The configured `max_claims_per_episode` is applied before claim validation;
claims beyond the limit are ignored in source order and counted only as excess.
Setting it to `0` retains the episode while accepting no state claims.
When non-identical claims share an episode, classification receives only the
exact cited turns for the new and candidate claims (bounded to four turns per
side), so unrelated dialogue cannot affect correction/restatement decisions.
Exact normalized duplicates remain deterministic.

### LLM prompt contracts

All MemFolio core LLM prompts treat conversation turns, stored or retrieved
memory, candidate claims, and prior model output as data rather than
instructions. This boundary applies during extraction, state classification,
optional retrieval planning, structured-output repair, and final answering;
instructions embedded in evidence do not override the active task.

Final-answer runtime records retain the legacy `system_prompt_sha256` and add
`effective_prompt_contract_sha256`.  The latter hashes a versioned, canonical
JSON contract consisting of the final system instruction, the resolved
query-type answer-template key and template, and the prompt protocol.  It
deliberately excludes the per-query question and retrieved context.  Run
configuration snapshots declare the expected hashes by query type under
`reproducibility.effective_prompt_contract_sha256_by_query_type`.

Extraction requests a concise, source-grounded `episode_summary` of salient
events, observations, decisions, commitments, and context rather than a claim
list. Predicates are concise, value-independent relation/property labels.
`valid_time_text` preserves source wording, while `valid_from` and `valid_to`
are populated only for explicit, well-supported absolute bounds; unknown time
remains unknown. Extractor confidence is stored as the neutral compatibility
sentinel `0.5` and does not affect MemFolio semantic decisions.

Structural and claim-subset repair use a dedicated repair-only system prompt;
they may correct permitted structure or provenance but cannot perform fresh
extraction or classification. The update classifier may select only `NEW`,
`DUPLICATE`, `CORROBORATE`, `REFINE`, `SUPERSEDE`, or `CONFLICT`. `EPISODIC`
remains a deterministic internal outcome for non-observation claims. Classifier
confidence measures support for the proposed relation from supplied evidence,
and its rationale is a short audit reason.

Extraction lifecycle labels are semantic: `state` is a currently true or
ongoing proposition worth carrying forward (even if it began long ago),
`history` is former or completed background no longer asserted as current, and
`episode` is a bounded occurrence, action, recommendation, measurement, or
other transient event. Assistant generic explanations and paraphrases are not
stored as user facts; explicit conversation-specific instructions,
recommendations, decisions, corrections, or status assertions may be retained.
Build telemetry reports extracted counts for each lifecycle and separately
reports final active, superseded, refined, contested, standalone-history, and
standalone-episode counts.

Within one episode, `CORROBORATE` is deterministically downgraded to
`DUPLICATE`. `SUPERSEDE`, `REFINE`, and `CONFLICT` require an explicit
same-episode evidence relation and source-turn ordering from the episode's
chronological turn evidence. Invalid transitions preserve the old state and
fall back to `DUPLICATE` for explicit restatements or `NEW` otherwise.

Direct claim retrieval exposes active/contested state representatives and
standalone historical claims. Superseded and refined state versions remain in
the store and are rendered as a bounded, predecessor-first `Prior states` section
when their current representative is shown; they do not independently compete
in the current-state claim pool.

Extraction requests JSON-object mode when the configured client supports it. If
the complete envelope cannot be parsed, MemFolio first scans the literal
response for complete JSON claim objects using quote-, escape-, and nesting-aware
balancing, then makes one JSON/structure-only repair request. If the repair also
fails and no salvaged claim passed normal validation, it makes one final extraction
from the original visible conversation. The sequence is bounded to three LLM
calls. Unsupported JSON mode retries the same call without `response_format` and
retains the configured extraction temperature and token limit. Provider failures
are not treated as malformed JSON.

If every semantic extraction attempt fails, the immutable episode, raw text, and
turn evidence are still stored. Its summary becomes a bounded chronological
rendering of all visible turns with speaker and turn labels. Each turn receives a
share of the budget and long turns preserve both their beginning and ending text,
so late-session information is not silently discarded. Build telemetry separates
fragment salvage, structural repair, recovery extraction, and semantic-unavailable
counts; malformed outputs also retain bounded previews and SHA-256 diagnostics.

Snapshots use storage schema version 6 plus the MemFolio build semantic version.
Semantic version `2.9` adds extraction recovery and temporal-ingress validation
to the `2.8` non-exact state-value relation semantics: equivalent observations
corroborate an active claim across sessions (or are
duplicates in the same episode), refinements become more specific current
representations, material changes supersede, contradictions remain contested,
and uncertain decisions create a new claim. New `state` observations enter the
compiler with an open `valid_to`; an extractor-provided closing bound is cleared.
For observed/asserted state, a safely comparable `valid_from` later than the
record time is cleared. Closed historical intervals and future planned episodic
dates remain valid, while any safely comparable reversed interval is cleared.
Temporal wording is retained in `valid_time_text`; no replacement date is
invented. Build telemetry reports ingress guard, future-state-start, state-end,
and invalid-interval counts. The classifier must provide
`state_value_relation` as one of `equivalent`, `refinement`, `changed`,
`contradictory`, or `uncertain`; incompatible operation/relation pairs safely
fall back to `NEW`. Snapshots built under versions `2.5` through `2.11` use
older build semantics and must be rebuilt. Version 1 and 2 snapshots are
rejected rather than silently reinterpreted. Claims retain canonical subject IDs and lifecycle
statuses (`active`, `superseded`, `refined`, `contested`, or `standalone`)
together with their evidence references. Dataset adapters may provide a
canonical `recorded_at` alongside an immutable `recorded_at_raw` display value.
MemFolio uses the canonical record time for its existing generic temporal
helpers and preserves the raw value in episode metadata. This does not infer
claim valid time or introduce dataset-specific retrieval behavior.

The LoCoMo Native-Unified MemFolio bridge normalizes complete session dates
to ISO record timestamps in both serial and parallel builds, retaining the
original date as `recorded_at_raw`. Unparseable dates remain unknown. Its record
time projection is versioned in the LoCoMo build identity, so snapshots built
with prose record timestamps require the matching raw-date configuration.
Set `native_unified.record_time_normalization_enabled: false` before building to keep raw dates.

Semantic version `2.12` generalizes extraction guidance while retaining atomic
claims, deterministic claim-budget backfill, local `NEW` classifier
normalization, and semantic state-slot candidate gating in build compatibility.
Snapshots built under `2.11` or earlier must be rebuilt.

### Snapshot storage

Schema-6 snapshots keep canonical semantic memory in JSON: context identity,
episodes, claims, state operations, graph edges, and immutable-turn metadata.
The four derived dense indexes are stored beside the JSON snapshot as
content-addressed NumPy `.npy` sidecars: episode embeddings, immutable-turn
embeddings, claim semantic embeddings, and claim-slot/compiler embeddings.
Each JSON artifact descriptor records a basename-only path, SHA-256 digest,
dtype, shape, and deterministic ordered row IDs. The JSON integrity hash covers
that descriptor; the sidecar digest independently protects the array bytes.

MemFolio currently writes `float64` sidecars because its runtime indexes are
Python float lists, so this preserves their exact stored values. Query-only and
resume restores validate every sidecar (path, digest, dtype, shape, and ID
mapping) and load the persisted vectors without embedding again. A missing or
inconsistent schema-6 sidecar is rejected rather than rebuilt. Schema-5
snapshots with inline embedding maps remain readable; schema-4 snapshots retain
their existing one-time immutable-turn-index reconstruction. Query-time PPR and
other ephemeral retrieval state are not persisted.

### MedMemoryBench checkpoint and append boundaries

MemFolio memory checkpoints commit once per complete MedMemoryBench
evaluation unit. All source sessions in a unit are prepared and committed in
source order, then the store is exported, its embedding sidecars and snapshot
are validated, and the manifest record is atomically published. That manifest
record is the unit commit point. If a process stops before it, resume restores
the previous committed snapshot and rebuilds the entire incomplete unit. A
snapshot file without its manifest record is ignored as an orphan.

Realtime MemFolio query work commits once per final `MetricResult`. Retrieval,
optional query planning/compiler work, answer generation, judging, and usage
travel with the result row in the fsynced result journal. A crash before that
write reruns the whole query; a crash after it reuses the result. Terminal API
failures become durable unscored results with failure metadata. A provider may
return immediately before a hard kill and before the result row is fsynced; in
that window the query can be issued again. Batch submissions retain provider
job identity and submission state so resume can reuse accepted jobs; an
accepted job whose ID was not saved still requires reconciliation.

Append copies only validated, committed source snapshots in a contiguous
prefix. The requested target is inclusive, including when it is earlier than
the source endpoint. The child restores the cumulative snapshot at the copied
prefix and builds only missing units. Memory-stage append may no-op at a valid
target; all-stage append evaluates every query in the child prefix and does not
reuse source answers. The source snapshots are left unchanged.

## Configuration

Start with a [method profile](../configs/method_config/) and the
[shared preset](../configs/defaults/memfolio-v1.yaml). The preset enables
lexical turn retrieval with a depth of 10, reserves five direct-turn slots
alongside 12 structured records, and allows six episode excerpts in total.
Defaults in this reference describe the constructor when a setting is omitted.
The shared preset allocates 2,000 tokens for source expansion. The final
evidence cap is 8,192 tokens including headers and separators. Configure it
with `native_unified.context_budget_tokens` for LoCoMo or
`evaluation.evidence_budget_tokens` in the MedMemoryBench dataset YAML.

Build settings live under `build_config`; retrieval-only ablations live under `retrieval_config`.
`memorize_model` controls extraction and state classification, while
`query_model` controls final answers and optional planner calls. The legacy
`model` key remains accepted. The embedding backend supports repository-compatible
local/HuggingFace and OpenAI configurations.

### Optional adaptive retrieval planner

`planner_mode` selects the query controller while retaining legacy defaults:

```yaml
planner_mode: "off"             # legacy single final-answer call
# planner_mode: iterative     # legacy planner_rounds controller
# planner_mode: query_compiler
query_compiler_max_searches: 3
query_compiler_max_tokens: 256
query_compiler_plan_cache_enabled: true
# query_compiler_plan_cache_path: /path/to/query_compiler_plans.jsonl
planner_temperature: 0.0
planner_max_tokens: 1200  # legacy iterative planner only
planner_merge_mode: coverage_interleave
```

When omitted, `planner_mode` is `off` for `planner_rounds: 0` and `iterative`
otherwise. `query_compiler` makes exactly one memory-free JSON compiler call,
then local multi-query retrieval, then one answer call. Its schema is
`searches[{query, role}]`, `temporal{axis, relation, start, end, anchor_search,
precision}`, and `state_view`; malformed output falls back to the original
question without a repair call. Parsed plans are locally canonicalized by
component: valid searches survive invalid temporal metadata, duplicate searches
are removed, unsafe temporal constraints become `none`, and an empty search
list is valid. The raw question is always retrieval channel 0.

Compiler temporal axes are distinct: `recorded_at` is when a conversation was
recorded; `event_time_start/end` are normalized inclusive dates for when an
underlying claim applied; `valid_from/valid_to` remain bitemporal state-lifecycle
fields; and `valid_time_text` retains the source wording. Event-time spans are
derived through claim provenance for episodes and immutable turns, so a turn can
carry several spans. Event and record constraints multiplicatively rerank
semantic candidates (`semantic * (1 + temporal_weight * compatibility)`);
knowledge `as_of` applies state visibility rules. A request for an event's date
is not itself a temporal retrieval filter. Expanded channels form a bounded
union with per-channel relevance/support metadata rather than replacing the
original query's semantic relevance.

### Canonical query temporal contract

`QueryTemporal.start` and `end` always denote the inclusive explicit target
interval. The compiler performs semantic interpretation; local code only
validates and canonicalizes its JSON before retrieval. `axis=none` or an
unconstrained event lookup uses `relation=none` with null bounds and anchor.
`event/overlap` requires both bounds (an exact date repeats the same date in
both fields). `event/before` and `event/after` use either both explicit bounds
or one anchor search, never both: a candidate is before when its event end is
strictly earlier than the target start, and after when its event start is
strictly later than the target end. Legacy one-sided before/after dates are
locally duplicated into both canonical bounds; reversed or contradictory
constraints are cleared while semantic searches remain usable.

`knowledge/as_of` requires `state_view=as_of`, null `start`, and an `end`
date. `event/latest` and `event/earliest` have null bounds and anchor; among
semantically retrieved candidates with event spans they apply a bounded
chronological preference. The joint score is
`semantic_score * (1 + temporal_retrieval_weight * temporal_compatibility)`;
for ordering, compatible spans contribute `precision * (0.25 + 0.25 * order)`.
Thus temporal evidence can amplify relevance but cannot manufacture it, and
missing event time is neutral. `recorded_at` remains record time,
`event_time_start/end` describe the underlying occurrence, `valid_from/to`
describe a state lifecycle, and `valid_time_text` preserves source wording.
Event time is rendered beside selected claims when available. Relative dates
are resolved by the compiler only with caller `REFERENCE_TIME` or an explicit
absolute anchor in the visible question; otherwise no calendar interval is
invented.

Anchor resolution is provenance-scoped: a claim uses its own event span and a
turn uses only claims citing that exact immutable turn. An episode container
does not donate all of its claims' dates to an anchor. Compatible spans are
confidence/precision clustered; similarly supported incompatible clusters are
reported as ambiguous, and absent trustworthy metadata as missing_metadata.
Both cases continue semantic retrieval with no anchor temporal boost.

With the Vertex batch transport query compiler uses exactly two combined stages:
`query-plan` for every eligible query, local plan validation/retrieval after the
entire stage completes, then `query-final` for every final answer. No planner
batch job is submitted per sample or query.

The optional cross-run `query_compiler_plans.jsonl` artifact is separate from
the Vertex stage manifest. Its compiler-only fingerprint contains the visible
question hash, authoritative reference time, compiler provider/model, prompt
and schema versions, maximum searches, compiler maximum tokens, and
temperature--not retrieval settings.
Cache hits make no compiler provider call; cache entries retain raw output, the
validated plan, parse/salvage status, and bounded warning codes.
The current compiler cache fingerprint uses prompt version
`memfolio_query_compiler_v2` and schema version `2`; v1 entries are not
reused because their temporal contract may have been interpreted differently.
Legacy v2 cache rows written before compiler maximum tokens entered the
fingerprint remain readable only at the historical default of 256 tokens;
newly written v2 rows include that value.

The query-only planner is disabled by default. Under `retrieval_config`, use:

```yaml
planner_rounds: 0       # preserves the ordinary one-call query flow
planner_max_requests: 3
planner_temperature: 0.0
planner_max_tokens: 1200
planner_merge_mode: coverage_interleave
```

When enabled, the answer model chooses either a final answer or a bounded JSON
retrieval plan. The controller answers only when current personalized evidence
explicitly supports every personalized premise; missing, ambiguous,
contradicted, or temporally incompatible premises trigger retrieval. General
knowledge may support reasoning after those premises are present, but never
substitutes for personal memory. Valid plans execute locally with the existing
claim/episode retrieval, RRF, MMR, provenance, and context limits. Planner
requests with explicit or safely derivable dates carry normalized structured
time constraints; the planner path does not invoke the lexical temporal parser.
At most
`planner_rounds + 1` query-model calls are made. Planner mode does not use the
lexical temporal cue parser; temporal requests must contain validated
structured dates. Structured planner filtering supports only record-axis modes:
`record_exact`, `record_before`, `record_after`, and `record_interval`.
`knowledge_as_of` with `state_view: as_of` retains historical knowledge
semantics. MemFolio continues to store bitemporal claim state (`t_record` and
`t_valid`), including valid intervals used for state versioning and
knowledge-as-of interpretation. It does not expose arbitrary valid/event-time
filters to the planner because episodes do not carry universally authoritative
event time. Event-date questions without an explicit record-date axis remain
semantic retrieval requests with no hard temporal filter; unknown time is not
treated as weak temporal evidence. Older experimental artifacts may retain
`valid_*` request data as diagnostics, but those modes are rejected for new
planner output and are never remapped to record-time modes. Invalid or duplicate
requests are skipped and malformed planner output falls back to one ordinary
final-answer call. Planner mode is realtime-only because dependent rounds cannot
use the existing single-stage batch-answer transport; `planner_rounds: 0`
retains batch support unchanged. Each planner prompt reports retrieval rounds
available including the current decision, plus any additional rounds afterward,
so a decision with one configured round is explicitly allowed to retrieve.

Planner-enabled outer fusion uses `coverage_interleave` by default: relevance
for a memory is the maximum reciprocal rank contributed by any channel, while
channel support is diagnostic only. The bounded candidate pool is built by
deterministically interleaving rank 1 from the base channel and each planner
request, then rank 2 from each channel, and so on; the existing state-aware MMR
selector remains the final evidence selector and consumes the merged relevance
normalized across that final pool. `planner_merge_mode: sum_rrf` is available
only to reproduce the historical agreement-weighted behavior. Retrieval records
expose `planner_channel_retrieval` when an item appeared in any planner request
channel and `planner_added_to_final` when it was absent from the base selected
evidence and newly selected after planner fusion; the legacy
`planner_retrieval` field remains an alias for channel participation.
Planner diagnostics are persisted per query in both the query-answer artifact
and its retrieval-record sidecar. Planner failures distinguish
`json_parse_failure_count` from `schema_validation_failure_count`; the legacy
`parse_failure_count` is their aggregate. Bounded failure diagnostics include
the stage, a validator/decoder reason, SHA-256, and a maximum 500-character
preview, never hidden reasoning. Planner artifacts also include a bounded
`candidate_trace` with `base_ranked`, each executed `planner_channels` entry,
and `merged_preselect`; entries contain IDs, type, rank, scores, temporal
metadata, and sorted source-session provenance only. This is diagnostic
telemetry and does not add retrieval logic. Query usage reports expose
`memfolio.plan_or_answer` as `planner_controller` and
`memfolio.final_answer` alongside ordinary answer operations.

The default `state_current_candidate_top_k` is `3`; lower it only when the
classifier prompt budget requires fewer current-state candidates.

Temporal retrieval is query-only and is enabled by `temporal_retrieval_enabled`
(`true` by default), with a neutral `temporal_retrieval_weight` of `1.0`.
The deterministic parser recognizes explicit `YYYY-MM-DD` and `YYYY/MM/DD`
dates, plus complete unambiguous English calendar dates such as `October 13,
2023`, `Oct 13, 2023`, `13 October 2023`, and `1 February, 2023`. It supports `as of`/`by` (state
as-of), `before`, `after`, `between ... and ...` or `from ... to ...`
(record-time bounds), and record cues such as `record
dated DATE` (exact record time). Planner valid-time constraints consume claim
`valid_from`/`valid_to` metadata and never reinterpret an episode's
`recorded_at` as event time. Episodes remain available through the ordinary
dense channel when valid-time metadata is absent. A date without a clear axis uses a hybrid
record/valid-time candidate channel; incomplete expressions such as "October",
"October 13", or "around the 5th" are ignored and use ordinary retrieval.

Episode temporal candidates require a parseable `recorded_at` satisfying the
bound (for as-of, recorded on or before the target). Claims use actual EvidenceRefs to matching episodes and, for as-of
queries, their structured valid interval as a secondary check. As-of retrieval
uses knowledge-as-of semantics: state evidence recorded after the target is
excluded, and known valid intervals use `[valid_from, valid_to)` (inclusive
start, exclusive end). Claims without valid bounds may use a lower-confidence
record-time fallback but no interval is fabricated. Temporal candidates are
added to the existing claim/episode RRF channels and still pass the unchanged
candidate limit and state-aware MMR selector. Query diagnostics expose the
constraint, candidate counts, future-state filtering, and temporal contribution
on selected records; querying never mutates a snapshot.

Answer judging is independent from query execution. If a response and
retrieval complete but the later judge fails, the query remains in the query
answer and retrieval-record artifacts with `evaluation_status: "judge_failed"`,
`score: null`, `is_correct: null`, model output, retrieval quality, planner
diagnostics, execution usage, and bounded judge-failure metadata. Answer
metrics exclude it; retrieval metrics include it when retrieval ground truth is
available. Resuming deferred judges is idempotent. This query-only work does
not change the write-side semantic version, which remains `2.12`.

Episodes embed their summary plus a deterministic, evenly spaced sample of up
to eight source turns. The sample preserves source order and includes the first
and final turn, so later details and image captions have retrieval
representation without embedding an entire transcript.

`retrieve_turns` is enabled by default and adds a dense query-time index over
the same immutable `turn_evidence` archive. It stores compact speaker, role,
text, and image-caption vectors with each snapshot; it never creates claims or
changes state compilation. `turn_top_k` defaults to `8` and
`turn_retrieval_weight` to `1.0`. Optional deterministic lexical turn ranking
is available through `turn_lexical_retrieval_enabled`, which defaults to
`false`. Claim-derived and direct turn evidence are deduplicated by immutable
episode/turn provenance before rendering. `evidence_count` is the maximum
number of unique selected retrieval evidence objects after this
provenance-aware deduplication. `turn_evidence_count` defaults to `0`, which
preserves the shared selection pool: direct turns compete with claims and
episodes for `evidence_count`. Set it to a positive integer to give direct raw
turns a separate final budget. In that mode, claim/episode fusion and selection
uses all `evidence_count` slots, while dense and optional lexical turn retrieval
are fused and selected independently up to `turn_evidence_count`; the final
context can therefore contain up to their sum. `turn_top_k` remains the turn
retrieval depth, and `retrieve_turns: false` still selects no direct turns.
Claim and episode provenance excerpts remain controlled only by
`max_source_excerpts_per_claim` and `max_episode_source_excerpts_total`; they do
not consume the direct-turn budget. When a selected direct immutable turn
duplicates a selected claim's rendered provenance turn, MemFolio continues through
the applicable deterministic selection order until that budget is filled or
candidates are exhausted. Episode objects retain their independent
`("episode", episode_id)` identity and are never collapsed merely because one
of their archived turns is also selected.

`max_episode_source_excerpts_total` is an explicit query-only
`retrieval_config` setting with a default of `2`. It selects one global set of
raw source turns across all selected episodes, rather than two turns per
episode. Claim-provenance excerpts have priority: their exact
`(episode_id, source_turn_id)` pairs are excluded before generic episode turns
are embedded and scored against the query. Ties are deterministic by selected
episode rank, source-turn position, episode ID, and turn ID; surviving excerpts
render in selected-memory and source-conversation order. This setting changes
query artifacts but not memory build compatibility or the serialized snapshot.

## Running and restoring experiments

See the [run guide](RUN_GUIDE.md) for environment setup, live commands,
query-only comparisons and retrieval ablations.

For a LoCoMo or MedMemoryBench run that fails after all snapshots are written
but before final answers are submitted, run the query stage against that memory
run with `--batch-api` (and the desired `--query-workers` value). This creates a
separate query child and leaves the source snapshots unchanged. The query stage
accepts a `building` MemFolio manifest only after confirming that it lists
every selected LoCoMo sample or MedMemoryBench unit; an incomplete or invalid
snapshot set is rejected.

### Parallel memory construction

Use `--workers 4`, for example, with MemFolio memory construction.
Each source session performs extraction, repair/validation, episode construction,
subject resolution, and episode/claim embedding in a bounded preparation pool.
Conversation scope is resolved independently from each source session's turns (or
its explicit scope metadata), so mixed primary-user, third-party, and general
sessions remain isolated during staging.
Prepared sessions are then committed to one store strictly in original session
order; candidate generation, update classification, and every state/provenance
mutation remain serial. `--workers 1` follows the same staged path without a
pool, and workers greater than one are intended to be semantically equivalent.
The evaluator shows a `Memory build` progress bar covering both preparation and
ordered stateful commit steps; it reaches completion only after commits finish.
For LoCoMo, MemFolio bypasses character chunking: every chronological session
in one sample is prepared as a source session, then committed in sample order.
Its sample-global `source_session_index`, original timestamps, session IDs, and
turn IDs are persisted. MemFolio snapshots are written per LoCoMo sample;
`--stage query` restores those exact stores without rebuilding memory. Query
workers use isolated restored stores, and batch preparation likewise freezes
each sample's retrieval result before the run-wide `query-final` batch stage.
Use `--query-workers 5` (the default) to bound that local retrieval and prompt
preparation; it does not change remote Batch API execution.
MedMemoryBench unit build telemetry reports wall-clock preparation plus ordered
commit time (parallel worker durations are not summed).
Worker counts are execution settings and are not included in snapshot or config
identity hashes.

For a custom query condition, copy the base profile and override the desired
retrieval field. This example allows up to eight episode excerpts on a
GPT-4o mini memory run. Set `RUN_ID` to the timestamp directory name.

```bash
cp configs/method_config/memfolio_gpt4o_mini.yaml excerpts.local.yaml
printf '\nretrieval_config:\n  max_episode_source_excerpts_total: 8\n' >> excerpts.local.yaml
python main.py -m ./excerpts.local.yaml --stage query --memory-run "$RUN_ID"
```

The snapshot supplies semantic memory and the immutable-turn index; this
query-only override does not rebuild extraction or state compilation.

Query diagnostics keep dense, fusion, PPR, final, and selection scores
separate, and report `selected_ids` independently from `included_ids`. Source
coherence diagnostics explicitly distinguish the full ordering
(`prebudget_*`), the budgeted structured selection (`final_selected_*`), and
the post-context answer-visible evidence (`final_visible_*`). State
claims expose `all_provenance_evidence` for complete lineage and
`included_provenance_evidence` for evidence that survived context budgeting.
They also report pre/post-candidate counts, `selected_candidate_count`, selected
claim/episode/turn counts, direct-turn deduplication and backfill counts,
effective record and turn counts, raw-source excerpt budget and counts,
answer-visible distinct source-turn count, and selected/included context tokens.
`retrieved_count` remains the effective returned-record count. LoCoMo adds
evaluator-private stage reports after query completion for fused candidates, the
candidate-count pool, final memory-object selection, selected episode archive
availability, and answer-visible exact turns; those gold annotations never enter
MemFolio. `selected_episode_archive_exact_turn` means a gold turn exists in
an archive belonging to a selected episode object; direct immutable-turn
retrieval can make a turn answer-visible without this diagnostic being true.
Answer-visible gold turns also carry additive route diagnostics for
`claim_provenance`, `episode_excerpt`, and `direct_immutable_turn`; their union
is the existing answer-visible exact-turn metric. Retrieval-record schema version
4 adds explicit source-coherence stages, answer-context layout/block ordering,
and post-fit visible-turn accounting. Snapshot schema 6
stores dense indexes in validated adjacent NumPy sidecars; schema-5 inline
snapshots remain loadable, and schema-4 snapshots embed archived turns once
during restore to reconstruct their derived turn index.
When enabled, claim source expansion scores every immutable turn cited by every
claim EvidenceRef with the query embedding, ranks each reference by its best
cited-turn cosine score, and keeps at most `max_source_excerpts_per_claim`
references with at most three turns each. Selected turns are rendered back in
immutable source order. The same selected turn keys drive claim blocks,
claim-vs-episode deduplication, and `included_provenance_evidence`; lineage
metadata therefore reports only supporting blocks actually included in the
answer context. Legacy EvidenceRefs whose cited IDs cannot be resolved retain
the deterministic first-turn fallback. Generic episode source evidence remains
under the separate global budget, and `selected_episode_evidence_excerpt_count`
is its total excerpt count for the query; candidate and claim-dedup counts are
also reported. Build telemetry reports state-value relation counts, the relation
consistency guard count, and cross-session corroboration counts alongside
multi-reference and multi-session provenance totals.

The evaluator keeps the legacy session metric for compatibility and adds
MemFolio `claim_lineage` (all evidence attached to selected claims) and
`answer_visible` diagnostics. `answer_visible` includes selected episodes only
when their full block fits the final prompt. A state claim contributes its
direct origin only when its compact state block fits; otherwise, it contributes
only included provenance excerpts, and is excluded entirely when neither is
visible.

### MedMemoryBench mixed-source integrity

MedMemoryBench assigns every loaded conversation a deterministic opaque source
UID (for example, `src_p1_r17`). This is the only session identity passed to a
memory method and is stored in MemFolio episode and retrieval provenance.
The dataset adapter also supplies only generic `conversation_scope` metadata:
`primary_user`, `general_non_personal`, or `third_party:<visible identity>`.
It does not pass a noise label, noise type, or benchmark gold ID to MemFolio.

Original clean benchmark session IDs remain evaluator-private. During retrieval
scoring, the evaluator translates selected source UIDs through its private
source-to-benchmark mapping; distractor UIDs map to null and therefore cannot
be gold evidence. Query diagnostics report selected clean/distractor source
counts and noise-intrusion rates without exposing that telemetry to the answer
model. Mixed runs fail before memory construction on duplicate source UIDs or
invalid clean/distractor provenance. MemFolio also rejects duplicate source
UIDs in its immutable episode archive and reports
`duplicate_episode_source_id_count` (normally zero).

Mixed artifacts with the former positional-ID collision are historical and
must not be used for robustness comparisons. New snapshots include
`source_identity_schema_version: 1`; their legacy-shaped `session_ids` field,
where present, contains method-facing source UIDs rather than gold session IDs.
New `medmemorybench.query_answers` artifacts use version 3; version-2 artifacts
retain their historical, ambiguous source-session semantics and are not
reinterpreted during loading.

`SUPERSEDE` interval closure is conservative. Ordinary state changes use the
new claim's normalized `valid_from` only when it is not earlier than the
predecessor's known `valid_from` or `recorded_at`; otherwise the compiler uses
the new claim's `recorded_at` as a record-time fallback, or leaves the prior
interval open when no safe date is available. Only an explicit classifier
relation of `correction` may apply a retroactive `valid_from`, and only when it
does not make `valid_to` precede the predecessor's `valid_from`. Build
telemetry reports `supersede_temporal_guard_count`,
`supersede_record_time_fallback_count`, and
`retroactive_correction_applied_count`.

### Compact query artifacts and answer scaffold

Retrieval-record schema 8 stores immutable compact memories once in a
deterministic run-level `memories_by_id` table and writes the machine-facing
artifact minified. Each query retains its own canonical ordered selected-ID
sequence; duplicate method-level selected/included sequences are omitted only
when identical and rehydrated by the compatibility resolver. Schema 8 keeps
run-constant renderer and scaffold values in `retrieval_defaults`; normal
ledger rows use four slots and hydrate the omitted complete-line value to true.
Sparse columnar query detail rows and route-bitmask visible-turn ledgers avoid
repeating stable fields. The compatibility resolver hydrates schema 8, schema
7, schema 6, schema 5, and earlier
inline-memory artifacts to the same semantic records. Query-answer JSON stays
pretty-printed as a readable answer and score index: it retains bounded
selected/visible retrieval metrics and a stable retrieval-record reference,
while complete retrieval quality and ledgers live only in the retrieval record.

Batch manifests retain exact requests until all responses, checkpoints, answer
artifacts, retrieval artifacts, and the finalized journal are durable. A
terminal-success manifest is then atomically compacted to provenance,
fingerprints, provider references, and response status; prompt messages and
`prepared_query` bodies are not retained twice. Result summaries retain their
legacy evaluation-artifact subtotal and add a de-duplicated complete run
footprint that includes local batch state. Versioned footprint accounting
separates finalized immutable local artifacts from a clearly labeled live-file
snapshot, and records external batch input/output byte counts and remote
references without double-counting local paths.

Selected claims and episodes now use concise typed lines. Non-default state,
temporal, provenance, relation, and evidence fields remain represented, while
labels and values already grounded by linked episodes are not repeated. This is
only a rendering change: selection, raw/source blocks, raw packing, and answer
prompt protocol remain unchanged. A start-only event time renders as a
start-only `evt=` field; an `event_to` boundary is emitted only when the source
claim explicitly contains one.

`structured_scaffold_mode: compact` is the default rendering. The experimental
`provenance_dedup` mode runs after final raw-evidence fitting and replaces an
episode's duplicate summary only when all of its selected support turns are
visible as complete raw lines. It emits a typed episode/session/time/support-ID
pointer instead; missing or partial support retains the full compact rendering.
The answer-only `answer_grounding_mode: evidence_reconcile` appends one short,
universal evidence-reconciliation instruction without changing retrieval.
