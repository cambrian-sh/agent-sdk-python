# Changelog

All notable changes to `cambrian-agent-sdk`. Versions before this file existed are
described by their git history.

## 0.1.11 (2026-12-26)

Gets the agent-loop fixes merged since 0.1.10 to live agents. Profiles may now set
`context_budget_tokens`; 0.1.10 and older refuse it as an unknown field, so premium's study
designer does not load with them.

**Breaking for users of 0.1.10:** the `final_answer` claims format that 0.1.10 published
is replaced (ENG-3430, below). The SDK still passes the claims on unchanged, but the
study plugin's answer check refuses a claim in the 0.1.10 format (`text`, `type`,
`backed_by`).

### Added

- **Profiles can set `context_budget_tokens`** (ENG-3547). The field bounds the prompt
  budget of one agent, within the bounds of Go's `agentprofile.ContextBudgetBounds`.
  SDK 0.1.10 and older refuse a profile that sets it, so premium's study designer fails
  to load.
- **Each model call records its temperature** (ENG-3422). `GenerateResult` and the
  run-trace chat span carry the temperature asked, sent and applied, and the output cap
  sent. The client stops sending a temperature on a lease whose generator said it ignores
  it.
- **No temperature on a lease's first call when the lease ignores it** (ENG-3463). The
  runtime hands the kernel's `_lease_ignores` key to the substrate client before `run()`.
  The result and the run trace still record the temperature asked and not applied.

### Changed

- **Breaking: the final answer's claims are pointers, not sentences** (ENG-3430). This
  replaces the format 0.1.10 published (`text`, `type`, `backed_by`). Each item of `final_answer.claims` is `{kind, study, run, result,
  statement_template}`. `kind` is `finding`, `lead`, `blocked` or `cannot_rule_out`. The
  agent writes no claim text and no number; the platform composes the sentences from the
  study records. The tool schema allows no other field, and the study plugin's answer
  check refuses a claim with any other field, the 0.1.10 fields included.
- **The agent-loop prompts no longer contradict each other** (ENG-3419). New native
  prompt versions: `react-action-protocol` v6, `react-anti-patterns` v4,
  `react-constraints` v5, `react-nudges` v8 and `react-tools` v4. A skill or form step that
  names its first tool is not overruled by "memory_query first". There is one arithmetic
  rule: no number the agent computed itself. The text protocol stays the frozen fallback.
- **History is summarised only when the summary pays off** (ENG-3547). The second
  compaction phase runs only when the summary brings the prompt under budget or frees
  `phase2_min_gain_pct` percent of it (default 25). Before, an agent whose working floor
  sat above its budget summarised one turn every round, 7 to 21 seconds each.

- **A vetoed call says how to go on** (ENG-3304). When the recurrence veto blocks a
  repeated failed call, the note now says the call was not run and what the agent can
  change: a new id, corrected arguments, a different design, another tool, or a final
  answer that says what failed. Getting past a tool failure is the agent's decision, not a
  question for the person (`react-nudges` v7). The parallel read-only path sends the same
  note. The gate now counts a call with a different id argument (`id` or `*_id`) as a new
  action, so a retry under a new id is not vetoed as a near-duplicate.
- **`ask_person` says what may be asked** (ENG-3304). The tool text limits questions to
  what the person knows: dates, goals, domain facts and decisions. It rules out platform
  internals (ids, blocks, operators, tool errors) and method choices
  (`react-control-verbs` v3).

### Fixed

- **A tool call on another target is not a repeat** (ENG-3493). The repeat guard vetoed
  a `list_objects` call on one kind after two failed calls on another kind. Two calls now
  name different targets when an id argument differs, or when a top-level argument holds a
  name-like token in both calls and the tokens differ. Exact repeats always count.
- **A repeated declared read runs again** (ENG-3548, ENG-3549). A tool whose owner
  declared read effects only is re-run on a repeat, instead of being refused as already
  done or served its stale stored answer. Writes and undeclared tools stay blocked.
- **A re-read tool answer is fenced once** (ENG-3548). Compaction now keeps each tool's
  raw output, so a served re-read no longer comes back fenced twice or as the offload
  pointer again.
- **Sandboxed agents can write their run trace** (ENG-3497). An existing trace folder is
  used as it is, without a check of its parent folders, which a sandboxed agent may not
  see.

## 0.1.10 (2026-12-01)

Lets live agents state the claims in their final answer. `final_answer` takes an optional
typed `claims` list that the kernel checks; core and premium already read it (ENG-3274).

### Added

- **The final answer can state its claims** (ENG-3274). `final_answer` takes an optional
  `claims` list: each claim's text, its type (`descriptive`, `explanatory`, `causal`,
  `estimate`, `forecast` or `lead`) and what backs it (`backed_by.study`, or
  `backed_by.records`: the ledger ids it was read from). The loop puts the list on the
  result's context as JSON under `_answer_claims` (`react.ANSWER_CLAIMS_KEY`), and the
  kernel hands it to its final-answer checks unchanged. A missing or empty list adds
  nothing. With the study plugin, an analytic claim needs a study that reported, and a lead
  must be labelled as one in the answer.

## 0.1.9 (2026-11-30)

Gets the fixes merged since 0.1.8 to live agents. A run whose every retry is cut off at the
model's output limit now ends as a partial result that says so, instead of a quiet error
(ENG-3212). A model that sends broken JSON as tool arguments is told so, rather than told
to shorten its output. Knowledge proposals can carry decimal values and span citations, and
an existing knowledge candidate can be put forward for commit. Agent profiles can read
skills from several folders. The payload fence now names where untrusted data came from, and
`MemoryClient.recall_actions` is a deprecated no-op. The vendored `cambrian_pb2` stubs are
regenerated for the new knowledge fields and RPC.

### Added

- **A run cut off at its output limit ends as a partial result** (ENG-3212). When every
  truncation retry is still cut off at `max_tokens`, `run_think` returns a partial result
  with `exit_reason: output_limit` (`stopping.EXIT_OUTPUT_LIMIT`) and names the limit, so
  the kernel and the caller see a cut-off answer, not a silent failure.

- **Skills from several folders** (ENG-2832, ADR-0075 Amendment A3). `skill_index` and
  `load_profile` accept several skill folders, in the order the kernel serves them; when
  two folders hold a skill of the same name, the first one wins.

- **Decimal knowledge values** (ENG-2323, ADR-0161 D2). `propose_knowledge` can send a
  decimal value (`KnowledgeValue.decimal`), always as plain decimal text, never with an
  exponent.

- **Span citations on knowledge proposals** (ENG-2588). `propose_knowledge` maps an
  item's `citations` onto the request (`ProposedKnowledgeItem.citations`,
  `KnowledgeCitation`), so a proposal can point at the exact spans it was read from.

- **`SubstrateClient.request_knowledge_commit(lease, candidate_id, reason=)`** (ENG-1768,
  kernel contract 0115): asks for an EXISTING knowledge candidate to be committed
  (Orchestrator/RequestKnowledgeCommit) — the `knowledge_commit` approval
  `propose_knowledge(request_commit=True)` raises for a new proposal. The kernel resolves
  who asks and for whom from the lease and refuses a candidate either cannot read; the
  vendored `_proto` stubs are regenerated.

### Deprecated

- **`MemoryClient.recall_actions` returns `[]` without calling the kernel** (ENG-1645).
  The kernel removed the ADR-0049 D4 actions lane: the action records it read are no
  longer written (owner decision 2026-11-14, ENG-1595), and a current kernel answers
  `x-lane=actions` from the fact lane, which would hand the caller facts labelled as its
  own actions. The method stays (published API) and emits a `DeprecationWarning`, like
  `recall_precedents`. Use `recall()` for facts.

### Changed

- **The payload fence names the trust source** (ENG-2223). Every `<untrusted_data>` block
  now carries `source="<class>"` after `provenance=`: the kernel's `domain.SourceClass`
  (user, operator, web, tool, other-agent, ingested), the label the Rule-of-Two gate
  reads, beside the rendering channel. `fence_untrusted` takes `source=`; without it the
  channel's default applies (`default_source_class`: recalled memory and worker results
  other-agent, ingested documents ingested, tool output web). A recalled memory names the
  kernel-stamped `_source_class` of its record. Held byte for byte to the kernel renderer
  by the shared fixture; a prompt that matched the old fence header exactly must allow
  the new attribute.

### Removed

- **`server.start_daemon`** (ENG-1607). It was an unused copy of the daemon loop;
  `daemon.start_daemon` is the one loop, used by `DaemonAgent.serve` and `IngressAgent`.

### Fixed

- **Malformed native tool-call arguments are no longer reported as a truncation**
  (ENG-1597). A native tool call whose `arguments` are not valid JSON was treated as cut
  off at the output limit whatever the stop reason, and the model was told to chunk its
  output. It is a truncation only when the provider stopped at `max_tokens`; otherwise the
  loop returns `_invalid_args` and answers with the new react-nudges v6 `invalid-args` note
  (the tool and the JSON error), bounded like the truncation retries. Every v5 nudge is
  byte-identical.

- **`safe_extra` renames `taskName` on every Python** (ENG-2230). `LogRecord` carries
  `taskName` only from Python 3.12, so on 3.10/3.11 an `extra={"taskName": ...}` field was
  not treated as reserved; the reserved set now lists it explicitly and behaves the same
  on every supported Python.

- **CI passes on Linux and Python 3.10** (ENG-2230, ENG-2622, ENG-2278). `host.py` checks
  the platform before its Windows-only registry calls, and the lint findings (import order,
  an unused import, an assigned lambda in a test) are fixed. No behaviour change.

### Documentation

- **`ArtifactManager.get` takes a run-ledger reference** (ENG-1979, ADR-0157 S4). The
  docstring now says so; the parameter keeps its old name for keyword callers.

## 0.1.8 (2026-11-18)

Ships heartbeat liveness (ADR-0070 D3): a kernel-spawned daemon or pool worker that stays
alive but can serve nobody is now detected and replaced by the kernel. Needs a kernel that
passes `--heartbeat-interval-ms` (cambrian-core with ENG-1348); against an older kernel
nothing changes. Also fixes the skill menu breaking the prompt cache across chat turns
(ENG-126), a pool worker whose class declares a different `agent_id` being refused by the
kernel (ENG-2129), and a worker's gateway failure reaching the kernel as an opaque INTERNAL
instead of the gateway's status code (ENG-2125); and the reasoning loop now recovers once
from a context overflow by shrinking the newest oversized tool result (ENG-2128). With a kernel
at contract 0111+, `remember()` reports the ingest status of what it stored and
`wait_until_searchable()` waits out a large document's background embedding (ENG-2143,
ENG-2176). The vendored `cambrian_pb2` stubs match kernel contract 0112 (ENG-2147, ENG-2143,
ENG-2170).

### Security

- **Recalled memory and tool output reach the model inside the payload fence** (ENG-94,
  ADR-0063). Every recalled memory (seed recall, `memory_query` steps and tool turns) and
  every tool result (text-path trajectory, native tool turns, oversize previews) is now
  rendered inside a nonce-delimited `<untrusted_data provenance="…" origin="…">` block
  whose text is one JSON-encoded line, so a recalled document or tool output that says
  "ignore previous instructions", forges a fence line or carries a fake closing tag stays
  data. The block is the kernel's own format (`cambrian-core/domain/untrusted_fence.go`),
  held byte for byte by a fixture the Go tests write
  (`tests/test_payload_fence.py`). New: `cambrian_agent_sdk.payload_fence`
  (`fence_untrusted`), `working_memory.render_recalled_memory` and
  `working_memory.fence_tool_output`. The fence's nonce is keyed on the block's content
  under a per-process secret, so the history the loop re-sends every round stays
  byte-identical (the provider cache keeps its prefix). Prompts that quoted tool output
  or memory text verbatim now carry it JSON-encoded inside the fence.

### Added

- **`remember()` reports the ingest status; `wait_until_searchable()`** (ENG-2176, contract
  0111, ENG-2143). A large document (at least the kernel's
  `execution.ingestion.background_embed_min_chunks`, default 256 chunks) is accepted at once
  and embedded in the background. `remember()` now returns a `RememberResult`: it IS the
  source-doc entity id `str` it returned before (existing callers are unchanged), with
  `.document_id` and `.status` (`IngestStatus`: `state` accepted | embedding | searchable |
  failed, `chunks_embedded` of `chunks_total`, `error`); against an older kernel both are
  empty. New `MemoryClient.ingest_status(document_id)` (`GetIngestStatus`; writer only, an
  unknown or foreign id raises `IngestStatusNotFound`) and
  `MemoryClient.wait_until_searchable(document_id_or_result, timeout=120, poll_interval=0.5)`,
  which polls until searchable, raises `IngestFailedError` on failed and `TimeoutError`
  (with `.status`) when the timeout passes. Exported: `IngestStatus`, `RememberResult`,
  `IngestFailedError`, `IngestStatusNotFound`, `INGEST_STATES`.

- **Heartbeat liveness** (ENG-1348, ADR-0070 D3). New `cambrian_agent_sdk.liveness`. When the
  kernel launches a long-lived process with `--heartbeat-interval-ms N`, the SDK sends a
  heartbeat on the process's SignalStream every N ms with no author code: a `DaemonAgent` or
  `IngressAgent` interleaves it on its open signal stream, and an AgentService worker (a chat
  pool worker) opens a heartbeat-only stream beside its server. A beat is WITHHELD while an
  `Execute` its caller abandoned (cancelled or past its deadline) is still running: the server
  is single-threaded, so such a worker can serve nobody, and the kernel kills it after N missed
  beats and restarts it through its restart policy. A long call whose caller is still waiting
  keeps beating (`busy`). Heartbeats are signals with `_signal_type: _heartbeat`; the kernel
  consumes them before routing, so they never reach a pipeline. `start_agent_server` takes
  `heartbeat_stream=False` for a process whose own signal stream carries the beats.

- **The reasoning loop recovers once from a context overflow** (ENG-2128). When a model call
  is refused `OUT_OF_RANGE` (`ContextOverflow`: the kernel's pre-send window check or the
  provider's own "prompt is too long"), `think()` replaces the newest oversized tool result
  in the conversation with the placeholder compaction already uses (its run-ledger id,
  readable with `ledger_get`, or else its cid) and retries that call once. If the retry
  overflows too, or there is no tool result to shrink, the step fails as before. The system
  tier, the user's turn and pinned skill turns are never shrunk. Each shrink is logged
  (`react_context_overflow_shrunk_retrying`), recorded as an `overflow_shrink` context-engine
  event and written as a `context.overflow_shrink` run-trace span. New
  `DefaultContextEngine.shrink_for_overflow`.

### Changed

- **Token estimate is content-aware** (ENG-1050). `context_engine.estimate_tokens` counts
  high-entropy runs (base64, hex: at least 64 characters mixing two of lower case, upper case
  and digits) at 1.3 characters a token instead of 4, the same rule as the kernel's pre-send
  context-window check. len/4 under-counted base64 2-3x, so compaction could report a prompt
  under budget that overflowed the model's window. Ordinary text is unchanged.

- **Re-vendored `cambrian_pb2` for kernel contracts 0110-0112**, all additive:
  - 0110 (ENG-2147, ENG-2154): the agent-plane `ErasureSelector.memory_note_ids` (name entries
    of the run principal's own memory notes) and `ErasureReceipt.redacted_messages` (the chat
    replies an erase redacted).
  - 0111 (ENG-2143): background embedding of large ingests — `IngestMemoryResponse.document_id`
    and `status` (`IngestStatus`) and the `GetIngestStatus` RPC (surfaced by the ENG-2176
    helpers above).
  - 0112 (ENG-2170): `IngestMemoryRequest.labels`, the writer's non-classification markers (a
    document revision's lifecycle `in-force` / `superseded`, `rev<N>`, corpus and document
    ids), carried beside `tags`; the kernel stores them on the document and every chunk, never
    treats them as classification, and reads `superseded` for the superseded-revision ranking.
    No SDK API change.

### Fixed

- **The skill menu no longer breaks the prompt cache across turns** (ENG-126). An agent on
  the full tool menu (`seed_tools_full`, e.g. the single-agent lane's chat agent and the
  profile workers) now also gets the full permitted skill menu (`list_skills` with no
  query; the kernel serves it sorted by name) instead of the top-3 skills ranked by the
  task text. The menu is rendered into the cached system tier, and a chat turn is a fresh
  run, so a per-message top-k changed that tier on every turn of a conversation and the
  provider re-read the whole system prompt at full price. Agents without
  `seed_tools_full` keep the task-relevant push.
- **A pool worker whose class declares a different `agent_id` is no longer refused by the
  kernel** (ENG-2129). `CognitiveAgent.serve()` now adopts `CAMBRIAN_AGENT_ID`, the registry
  id the kernel launched the process as and minted its per-instance token for, over the id
  the class declares, the way a daemon adopts `--agent-id`. Before, the declared id went out
  as `x-agent-id` and every memory, LLM gateway and tool call was refused UNAUTHENTICATED.
  A mismatch is logged once at WARN naming both ids. With `CAMBRIAN_AGENT_ID` unset (an agent
  started by hand) the declared id is kept. New helper `channel.kernel_agent_id`.
- **A worker whose `run()` ends on a gateway failure now answers with the gateway's code, not
  INTERNAL** (ENG-2125). When the exception chain holds a `GenerateError` coded
  `UNAUTHENTICATED`, `PERMISSION_DENIED`, `RESOURCE_EXHAUSTED` or `UNAVAILABLE`, the worker's
  Execute status carries that code (as it already did `OUT_OF_RANGE` for a context overflow),
  so the kernel's self-healer and the chat lane see a refused credential, a rate limit or a
  provider outage instead of an opaque INTERNAL. The provider's retry delay travels too:
  `GenerateError.retry_delay` (seconds, or `None`) is read from the gateway's
  `google.rpc.RetryInfo` detail and written back on the worker's status. Any other failure,
  including an author bug, stays INTERNAL.

## 0.1.7 (2026-11-18)

Releases the lease fixes: on 0.1.6 the reasoning loop's skill menu and the artifact calls sent
no lease, so an authenticated kernel refused the menu `no_lease` on every chat turn.

### Fixed

- **Skill and tool menus present the running task's lease** (ENG-2087). `SubstrateClient.
  list_skills`, `list_tools` and `find_tools` called without `session_token_id` inside a task
  now send the task's lease as `x-lease-id`, as memory reads have since 0.1.6. The reasoning
  loop's skill menu sent no lease at all, so a kernel on an authenticated deployment refused
  it `no_lease` on every chat turn and composed step. A use_skill load still sends its run
  key as `x-session-token` too.

- **Artifact calls present the running task's lease** (ENG-2086). `ArtifactManager.save`, `get`
  and `list_from_step` take an optional `session_token_id` and otherwise send the task's lease
  as `x-lease-id`, so an upload is filed in the run, session and step it was made in and an
  artifact read resolves the caller's conversation owner. `save` returns the artifact reference
  (a ledger id), as it has since ADR-0157 S4.

## 0.1.6 (2026-11-18)

The first release that ships `cambrian_agent_sdk.channel`, the unix kernel-socket path a
sandboxed agent uses to reach the kernel (ADR-0157 S2/S5). 0.1.5 on PyPI lacks it, so a
release-built agent environment could not boot a sandboxed agent (ENG-2033). Everything below
was unreleased until now.

### Changed

- **Memory reads present the running task's lease by default** (ENG-518, owner decision
  2026-11-14). `MemoryClient.recall` / `recall_actions` / `recall_entity` called without
  `session_token_id` inside a task now send the lease the kernel dispatched that task under
  (bound by the runtime around `run()`). A kernel on an authenticated deployment refuses a
  lease-less agent-plane memory read (`no_lease`); an explicit `session_token_id` still wins,
  and outside a task nothing is sent.

### Added

- **Vendored stubs for `PreviewForgetResponse.truncated`** (ENG-1953; kernel contract 0107,
  additive). The kernel now floors a query-form forget preview on each hit's cosine to the
  query and caps it at `execution.erasure.preview_max_candidates`; `truncated` is set when the
  cap cut the list (narrow the query to reach the rest). No client method is added.

- **Vendored stubs for the query form of `PreviewForget`** (ADR-0137 D2, ENG-1948; kernel
  contract 0106, additive). `PreviewForgetRequest.query` (free text, exclusive with
  `selector`) and `ErasureCandidate.snippet` (a clipped excerpt of the caller's own text, set
  on query previews only). The kernel resolves the query with the caller's own scoped recall;
  every hit becomes its whole document and only records the caller wrote are listed. No client
  method or ReAct action is added (owner decision 2026-11-17); agents reach it through the
  kernel's `forget_memory` tool, which gained a `query` argument.

- **Vendored stubs for the memory-erasure RPCs** (ADR-0137 S6, ENG-411 stage C; kernel
  contract 0105). `cambrian_agent_sdk/_proto` now carries `PreviewForget`, `Forget` and
  `ListMyErasures` with `ErasureSelector` / `ErasureCandidate` / `ErasureReceipt`. No client
  method or ReAct action is added: agents erase through the kernel's `forget_memory` tool on
  their tool menu (offered only when the kernel enables agent erasure).

- **Structured managed generation** (ADR-0139 C1, wave 1d). `SubstrateClient.generate_request(
  lease, *, system, messages, response_schema, cache_ttl, max_tokens, temperature, stop,
  strict)` returns a `GenerateResult` with `text`, `tool_calls`, `stop_reason`, `usage`
  (`GenerateUsage`: input/output, cache read/write, `cache_write_known`, `estimated`),
  `ignored` (request fields the model did not honour) and `model`. `generate`,
  `generate_stream` and `generate_with_tools` keep their signatures and accept the same
  keywords; `generate_with_tools` now returns a `GenerateResult` that still unpacks as
  `(text, tool_calls, stop_reason)`. `max_tokens`/`temperature` use field presence
  (`None` = model default, `0.0` is sent). System text goes only in `system`: a
  `"system"`-role message raises `InvalidRequest` before any RPC. Status codes map to
  typed errors, all also `grpc.RpcError`: `InvalidRequest` (INVALID_ARGUMENT),
  `SchemaValidationFailed` (ABORTED), `GenerationResourceExhausted` (RESOURCE_EXHAUSTED),
  `ModelUnavailable` (UNAVAILABLE), `GenerateError` (other); FAILED_PRECONDITION /
  UNIMPLEMENTED on `generate_with_tools` stay `ToolCallingUnsupported`. Against a kernel
  that predates C1 the stream also carries the flattened prompt, and a reply without
  `usage` sets `result.legacy_kernel`.
- **The ReAct loop sends a cached system tier plus messages** (ADR-0139 D2). Role,
  constraints, anti-patterns, the action protocol (tool policy, skill index) and the
  per-turn contract are one `system` block with `cache=True`, byte-identical across a
  run's turns; the task, the trajectory and per-turn notices (for example "Memory budget
  is exhausted", formerly a constraint) are the user turn. `cache_ttl` defaults to
  `"short"`; set `CognitiveAgent.cache_ttl = "long"` or `CAMBRIAN_AGENT_CACHE_TTL`. The
  loop degrades to the legacy single prompt when the kernel reports `system` as ignored,
  refuses the structured call, or the substrate predates it. `helpers.build_prompt_parts`
  / `PromptParts` expose the split; `build_prompt` is unchanged.
- **ReAct prompt texts in the prompt library** (ADR-0139 C4): `prompts/react-constraints`,
  `react-anti-patterns`, `react-action-protocol`, `react-turn`, `react-nudges` (v1,
  fragment sets read with `prompt_library.fragment(id, section)`). Renders are identical
  to the previous inline text except two lint fixes: "Output EXACTLY ONE JSON object" ->
  "Output exactly ONE JSON object", "TOOL BUDGET EXHAUSTED" -> "Tool budget exhausted".
  Each call logs (debug) the prompt ids, versions and static hashes and the system text's
  sha256.

- **Source metadata on memory** (ADR-0136 Amendment A3). `MemoryClient.remember()` takes
  keyword-only `source_kind`, `title` and `author`, and a part may carry a speaker as a
  third element, `parts=[(text, occurred_at, speaker), ...]`. All are descriptive: the
  kernel never lets `author` replace the authenticated writer, and speakers never enter
  the stored text. Vendored stubs re-generated from core's `cambrian.proto`
  (`IngestMemoryRequest` fields 9-11, `MemoryPart.speaker` = 3; grpcio-tools 1.81.1).
- **Event time on memory** (ADR-0134, kernel contract 0099). `MemoryClient.remember()`
  takes keyword-only `occurred_at` (when the content happened), `parts=[(text,
  occurred_at), ...]` for multi-message content such as a chat's turns (replaces `text`),
  and `time_precision` (`year` … `second`, see `TIME_PRECISIONS`). `recall()` takes
  `reference_time` (the asker's "now"), `event_after` (inclusive) and `event_before`
  (exclusive). Every time must be timezone-aware: a naive `datetime` raises `ValueError`
  before any RPC, because the SDK will not guess a zone. Every recall result dict
  (`recall`, `recall_actions`, `recall_precedents` (removed 2026-11-05; now returns `[]`), `recall_entity`) gains `event_time` /
  `event_time_end` (aware UTC `datetime` or `None`), `time_source` (`TIME_SOURCES`) and
  `time_precision`. A kernel without the event window wired answers `UNIMPLEMENTED` for
  `event_after`/`event_before` rather than ignoring them.
- **One channel builder, with a credential and a TLS path** (ADR-0130 D1/D4,
  `cambrian_agent_sdk/channel.py`). Every dial to the kernel — `Agent.serve`, the daemon
  `SignalStream`, the lazily-dialed `SubstrateClient` — now goes through `build_channel`.
  It reads `CAMBRIAN_AGENT_TOKEN` (the agent's own secret, presented as
  `authorization: Bearer` on every RPC), `CAMBRIAN_AGENT_ID` (sent as `x-agent-id` where
  the call did not set one) and `CAMBRIAN_TLS_CA` (a PEM root; set ⇒ TLS channel, with
  `CAMBRIAN_TLS_SERVER_NAME` to override the verified hostname). The kernel injects the
  token and id into the agents it spawns. Without a root the channel is plaintext and the
  SDK logs one WARN per process, which is the expected shape on a loopback kernel running
  with `server.insecure_localhost=true` — nothing changes for that deployment.

### Deprecated

- **`DeterministicAgent`** (owner decision 2026-10-31). Defining a subclass now emits a
  `DeprecationWarning`, once per subclass, attributed to the module that defines it, so an
  agent run as `python agent.py` sees it under Python's default warning filter. Why: the
  kernel marks trait `"tool"` deprecated (superseded by kernel-owned tools, ADR-0039 A1.3),
  removed the static-bid bypass (ADR-0023), and its default capability-typed dispatch
  (ADR-0100) solicits no bids, so the class's defining feature, a static
  Confidence=1.0 / 5 ms bid, no longer reaches any selection path.

  Migrate by subclassing `CognitiveAgent` and overriding `run()` with the scripted logic;
  agents are dispatched by the capabilities their manifest declares. Note the manifest
  trait changes from `"tool"` to `"cognitive"`, so the kernel will interview the agent and
  may draft it as a verifier (kernel system agents are interview-exempt either way). A
  deterministic kernel function belongs in the kernel tool registry, invoked via
  `ExecuteTool`.

  Nothing else changes: `trait` stays `"tool"`, `propose()` still returns the static bid,
  and the class will be removed only after the kernel drops `TraitTool`.

- **`MemoryClient.recall_precedents`** (owner decision 2026-11-05,
  `cambrian-knowledge/decisions/scenes-cancelled.md`). Precedents and scenes were
  removed from the kernel, including the `x-lane=precedents` lane. The method stays as a
  shim: it emits a `DeprecationWarning` and returns `[]` **without calling the kernel**,
  because a current kernel would answer the lane from the fact lane and hand back facts
  labelled as prior transitions. Use `recall()` for facts.

### Removed

- **`HTTPChatIngress`** (owner decision 2026-11-14, ENG-1449; deprecated since ADR-0142
  K-5). It was an unauthenticated loopback HTTP chat endpoint: anyone who could reach its
  port spoke as every conversation it served. Its only consumer, the airline benchmark
  driver, now drives conversations through the authenticated operator plane
  (`OpenConversation` / `SendTurn`). A person or harness talks to Cambrian through that
  plane; a transceiver entry point subclasses `IngressAgent`.

- **`DeterministicAgent`** and the agent trait **`"tool"`** (owner decision 2026-11-14,
  ENG-1351; deprecated since 2026-10-31). No agent in any repository used them. A scripted
  capability subclasses `CognitiveAgent` and overrides `run()`, or becomes a kernel-owned
  tool invoked via `ExecuteTool`. The kernel now refuses a manifest declaring
  `"trait": "tool"` (the agent is not registered) and migrates registry records stored
  with it.

- **The `recall_precedents` ReAct action** (same decision). The action protocol
  (`prompts/react-action-protocol/v1.md`, text and native variants) no longer advertises
  it, the loop no longer handles it, it is no longer a native control verb, and the
  `recall_precedents` trajectory step and its `<precedent>` rendering are gone from
  `working_memory`. `tests/golden/react_prompts_v1.json` was updated deliberately: the
  only change in every action-protocol render is the removed `recall_precedents` bullet.
