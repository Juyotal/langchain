---
title: "feat(langchain): Add TokenBudgetMiddleware for token-usage budgets"
date: 2026-06-22
type: feat
status: proposal
depth: standard
target_repo: langchain-ai/langchain
package: langchain (libs/langchain_v1)
---

# feat(langchain): Add `TokenBudgetMiddleware` for token-usage budgets

> **Dual purpose:** This document is both an implementation plan and the body of an
> upstream GitHub feature-request issue. The "Problem", "Proposal", "Alternatives", and
> "Scope" sections are written to stand alone as the issue. The "Implementation Units"
> section is the build plan for after a maintainer assigns the issue.
>
> **AI-agent disclaimer:** This proposal and plan were drafted with the assistance of an
> AI coding agent. A human will review and own the resulting PR.

---

## Summary

Add a new agent middleware, `TokenBudgetMiddleware`, to the actively-maintained
`langchain` package. It tracks cumulative LLM token usage across model calls during agent
execution and halts the agent when a configured token budget is exceeded — the
consumption-based counterpart to the existing `ModelCallLimitMiddleware`, which caps the
*number* of calls but not the *tokens* those calls consume.

The middleware mirrors `ModelCallLimitMiddleware` in structure, ergonomics, and exit
semantics so that it feels native to the existing middleware suite. Scope is deliberately
narrow: token budgets only, one package, no monetary-cost estimation in this iteration.

---

## Problem

Production agents can consume an unbounded number of tokens within a small number of model
calls. A single call can range from a few hundred to hundreds of thousands of tokens
depending on accumulated context, tool outputs, and retrieved documents.

The current middleware suite (`libs/langchain_v1/langchain/agents/middleware/`) offers two
relevant guards:

- `ModelCallLimitMiddleware` — caps the **number** of model calls (thread/run scoped).
- `ToolCallLimitMiddleware` — caps the **number** of tool calls.

Neither bounds **token consumption**. A run that stays under a 10-call limit can still burn
through a very large token volume if context grows quickly. `SummarizationMiddleware` and
`ContextEditingMiddleware` *reduce* context reactively but are not budget guards — they do
not stop a run when a ceiling is reached, and they cannot enforce a hard limit.

Users today must wire this themselves with custom `before_model` / `after_model` hooks,
re-reading `usage_metadata` and managing state by hand. The data needed for a clean,
reusable middleware already exists in core:
`AIMessage.usage_metadata` (`UsageMetadata` with `input_tokens`, `output_tokens`,
`total_tokens`) is defined at `libs/core/langchain_core/messages/ai.py` and is populated by
all major partner integrations.

**Demand signal.** Issue #35766 ("Make `ToolCallLimitMiddleware` proactive via
`before_model` hook") shows live community interest in proactive, consumption-aware limiting
in exactly this area. Several prior PRs attempted token tracking/budget middleware
(#35381, #35751, #35753) and were closed **without maintainer comment** — consistent with
the repo's issue-first rule (unassigned PRs are closed on process), not a technical
rejection. No token/cost budget middleware exists in the current tree.

---

## Proposal

Introduce `TokenBudgetMiddleware` that:

1. Accumulates token usage from each model response via `after_model`, reading
   `usage_metadata` off the most recent `AIMessage`.
2. Enforces configurable budgets via `before_model`, jumping to `end` (with an explanatory
   `AIMessage`) or raising `TokenBudgetExceededError`, matching `ModelCallLimitMiddleware`'s
   `exit_behavior` contract.
3. Supports independent **input**, **output**, and **total** token limits, at both
   **thread** and **run** scope.
4. Provides both sync and async hook variants.

### Public API (directional, not final)

```python
from langchain.agents.middleware import TokenBudgetMiddleware
from langchain.agents import create_agent

budget = TokenBudgetMiddleware(
    thread_total_limit=200_000,   # cumulative across all runs on the thread
    run_total_limit=50_000,       # cumulative within a single invocation
    run_input_limit=None,         # optional finer-grained caps
    run_output_limit=None,
    exit_behavior="end",          # "end" | "error"
)

agent = create_agent("openai:gpt-5.5", middleware=[budget])
```

At least one limit must be specified, mirroring `ModelCallLimitMiddleware`'s constructor
validation. `exit_behavior` accepts `"end"` (inject an `AIMessage` and jump to end) or
`"error"` (raise `TokenBudgetExceededError`).

---

## Key Technical Decisions

### KTD1. Token budgets only; monetary cost deferred

This iteration tracks **tokens**, not dollars. Monetary cost requires per-model,
per-provider pricing tables that drift constantly and would couple the middleware to a
pricing data source — a materially larger and higher-maintenance surface. Tokens are
provider-reported, stable, and already in `usage_metadata`. A future `CostBudgetMiddleware`
(or a `cost_per_1k_tokens` mapping option) can build on this once the token foundation
lands. Noted under "Deferred to Follow-Up Work".

### KTD2. Read `usage_metadata` defensively

`usage_metadata` is `UsageMetadata | None` on `AIMessage`
(`libs/core/langchain_core/messages/ai.py`). Not all responses carry it: some partners omit
it, and the most recent message may not be an `AIMessage` in every state. The accumulator
must:

- Locate the most recent `AIMessage` in `state["messages"]`.
- Treat a missing message, missing `usage_metadata`, or missing individual fields as a
  zero contribution for that step (accumulate nothing), never raising.
- Optionally expose a strict-mode consideration as a follow-up (warn when a budget is set
  but the model never reports usage), kept out of v1 to avoid noisy logging defaults.

This mirrors how token-aware code elsewhere degrades gracefully rather than failing the run
because a provider under-reports usage.

### KTD3. Thread vs. run scope semantics match `ModelCallLimitMiddleware`

- **Thread scope** persists across runs (invocations) on the same thread — backed by a
  `PrivateStateAttr` field that is checkpointed.
- **Run scope** resets each invocation — backed by an `UntrackedValue` + `PrivateStateAttr`
  field, exactly as `run_model_call_count` is declared in `ModelCallLimitState`
  (`libs/langchain_v1/langchain/agents/middleware/model_call_limit.py`).

Reusing the existing channel annotations guarantees identical persistence behavior and
avoids inventing new state mechanics.

### KTD4. Check `before_model`, accumulate `after_model`

`before_model` is the proactive guard: it checks the *already-accumulated* usage against
limits before issuing the next call, jumping to `end` or raising. `after_model` adds the
just-produced response's usage. This means the budget is enforced on the call *boundary*:
a single call may overshoot a limit (since the limit is checked before the next call, not
mid-stream), which matches `ModelCallLimitMiddleware`'s "check the running count, then act"
behavior and is the correct, predictable semantics for a budget guard. Documented in the
docstring so users understand the boundary behavior.

### KTD5. Separate input/output/total limits

`UsageMetadata` already separates `input_tokens`, `output_tokens`, and `total_tokens`, so
exposing independent caps is low-cost and more expressive (e.g., cap expensive output
tokens distinctly). All limits are optional and `None` means "no limit", composing the same
way `thread_limit`/`run_limit` do today.

---

## High-Level Technical Design

State + hook flow, mirroring `ModelCallLimitMiddleware`:

```mermaid
flowchart TD
    A[agent step] --> B{before_model}
    B -->|accumulated usage >= any set limit| C{exit_behavior}
    C -->|end| D[inject AIMessage + jump_to end]
    C -->|error| E[raise TokenBudgetExceededError]
    B -->|under budget| F[model call]
    F --> G[after_model]
    G --> H[read latest AIMessage.usage_metadata]
    H --> I[accumulate input/output/total\nfor thread + run scope]
    I --> A
```

State schema (extends `AgentState`, all fields `NotRequired` + private):

```text
TokenBudgetState:
  thread_input_tokens   : Annotated[int, PrivateStateAttr]
  thread_output_tokens  : Annotated[int, PrivateStateAttr]
  thread_total_tokens   : Annotated[int, PrivateStateAttr]
  run_input_tokens      : Annotated[int, UntrackedValue, PrivateStateAttr]
  run_output_tokens     : Annotated[int, UntrackedValue, PrivateStateAttr]
  run_total_tokens      : Annotated[int, UntrackedValue, PrivateStateAttr]
```

> Directional guidance for reviewers — field set may be trimmed during implementation if
> some scope/dimension combinations prove redundant.

---

## Output Structure

```text
libs/langchain_v1/
├── langchain/agents/middleware/
│   ├── token_budget.py            # NEW — middleware, state, exception, message builder
│   └── __init__.py                # MODIFIED — export new symbols
└── tests/unit_tests/agents/middleware/implementations/
    └── test_token_budget.py       # NEW — unit + agent-integration tests
```

---

## Implementation Units

### U1. `TokenBudgetMiddleware` core module

**Goal:** Implement the middleware, its state schema, the exception type, and a shared
limit-exceeded message builder.

**Requirements:** Satisfies KTD1–KTD5.

**Dependencies:** none.

**Files:**
- `libs/langchain_v1/langchain/agents/middleware/token_budget.py` (create)

**Approach:**
- Model the file directly on
  `libs/langchain_v1/langchain/agents/middleware/model_call_limit.py`:
  - `TokenBudgetState(AgentState[ResponseT])` with the six `NotRequired`/private fields from
    the design sketch (thread fields `PrivateStateAttr`; run fields `UntrackedValue` +
    `PrivateStateAttr`).
  - `TokenBudgetExceededError(Exception)` carrying current usage + configured limits, with a
    message built by a `_build_budget_exceeded_message(...)` helper (parallels
    `_build_limit_exceeded_message`).
  - `TokenBudgetMiddleware(AgentMiddleware[TokenBudgetState[ResponseT], ContextT, ResponseT])`
    with `state_schema = TokenBudgetState`.
- Constructor: keyword-only optional limits
  (`thread_total_limit`, `run_total_limit`, `thread_input_limit`, `run_input_limit`,
  `thread_output_limit`, `run_output_limit`), plus `exit_behavior: Literal["end", "error"]
  = "end"`. Raise `ValueError` if all limits are `None` or `exit_behavior` is invalid.
- `before_model` decorated `@hook_config(can_jump_to=["end"])` + `@override`: compare each
  accumulated dimension against its set limit; on breach, raise (error) or return
  `{"jump_to": "end", "messages": [AIMessage(...)]}` (end). `abefore_model` delegates to
  `before_model` (matches existing async pattern).
- `after_model` + `aafter_model`: find the latest `AIMessage` in `state["messages"]`, read
  `usage_metadata` defensively (KTD2), and return incremented thread + run counters.
- Google-style docstrings with a usage example using a current GA model id; document the
  call-boundary semantics from KTD4.

**Patterns to follow:** `model_call_limit.py` (state channels, `hook_config`, sync/async
delegation, exit-behavior branching, message-builder helper).

**Test scenarios:** covered in U3 (kept in one test module per repo convention).

**Verification:** module imports cleanly; `make lint` and `mypy` pass for the new file;
all public symbols carry type hints and docstrings.

---

### U2. Register exports

**Goal:** Make the new symbols importable from `langchain.agents.middleware`.

**Requirements:** Public API discoverability consistent with peers.

**Dependencies:** U1.

**Files:**
- `libs/langchain_v1/langchain/agents/middleware/__init__.py` (modify)

**Approach:** Add an import line for `TokenBudgetMiddleware`, `TokenBudgetState`, and
`TokenBudgetExceededError`, and add the names to `__all__`, alphabetically consistent with
how `ModelCallLimitMiddleware` is registered (import near line 11, `__all__` near line 64).

**Patterns to follow:** existing `ModelCallLimitMiddleware` registration in the same file.

**Test expectation:** none — covered indirectly by U3's `from langchain.agents.middleware
import TokenBudgetMiddleware`. (Pure export wiring.)

**Verification:** `from langchain.agents.middleware import TokenBudgetMiddleware,
TokenBudgetState, TokenBudgetExceededError` succeeds.

---

### U3. Unit + integration tests

**Goal:** Prove the hooks enforce and accumulate correctly, and that the middleware works
end-to-end through `create_agent` with a model that reports `usage_metadata`.

**Requirements:** Repo rule — every new feature MUST have unit tests; no network in unit
tests.

**Dependencies:** U1, U2.

**Files:**
- `libs/langchain_v1/tests/unit_tests/agents/middleware/implementations/test_token_budget.py`
  (create)

**Approach:**
- **Hook-level tests** (no model needed): construct `TokenBudgetState` dicts directly and
  call `before_model` / `after_model`, exactly as `test_model_call_limit.py` does. This
  isolates budget logic from model behavior.
- **Agent-integration test:** `FakeToolCallingModel`
  (`tests/unit_tests/agents/model.py`) does **not** populate `usage_metadata`. Use a small
  fake model that attaches `usage_metadata` to its `AIMessage` (extend the existing fake, or
  use `langchain_core.language_models.fake_chat_models.GenericFakeChatModel` with messages
  carrying `usage_metadata`) so the accumulator has real data to read. Wire it through
  `create_agent` with `InMemorySaver` to also exercise thread-scope persistence across two
  invocations.

**Patterns to follow:**
`tests/unit_tests/agents/middleware/implementations/test_model_call_limit.py`.

**Test scenarios:**
- *Happy path — under budget:* accumulated usage below all limits → `before_model` returns
  `None`.
- *Accumulation:* `after_model` with a response of input=100/output=50/total=150 increments
  thread and run counters by those amounts; a second call accumulates additively.
- *Total limit, end behavior:* thread total at/over `thread_total_limit` → returns
  `jump_to="end"` with one `AIMessage` whose content names the breached limit and the
  count/limit (e.g., `"thread total (200000/200000)"`).
- *Run total limit, end behavior:* run total at/over `run_total_limit` → `jump_to="end"`
  with a message naming the run limit.
- *Input and output limits independently:* a state breaching only `run_output_limit` (input
  under) triggers on output; symmetric case for input.
- *Error behavior:* with `exit_behavior="error"`, a breach raises `TokenBudgetExceededError`
  whose message names the breached dimension/scope and counts.
- *Constructor validation:* all-`None` limits → `ValueError`; invalid `exit_behavior` →
  `ValueError`.
- *Missing usage_metadata (KTD2):* `after_model` with a latest `AIMessage` that has
  `usage_metadata=None`, and with no `AIMessage` present, accumulates nothing and does not
  raise.
- *Async parity:* `abefore_model` / `aafter_model` produce identical results to their sync
  counterparts for a representative breach and accumulation case.
- *Thread persistence (integration):* across two `create_agent` invocations on the same
  thread id, thread counters carry over while run counters reset; the budget halts the
  second run when the thread total is exceeded.

**Verification:** `make test` (unit, no network) passes for the new module;
`make format`, `make lint`, and `mypy` pass from `libs/langchain_v1`.

---

## Scope Boundaries

**In scope:** token-only budgets (input/output/total) at thread/run scope; sync + async;
`end`/`error` exit behavior; the new module, its exports, and tests — all within
`libs/langchain_v1` (one package).

**Non-goals:**
- Changes to any other package or partner integration.
- Modifying `ModelCallLimitMiddleware`, `SummarizationMiddleware`, or
  `ContextEditingMiddleware`.
- Mid-stream/streaming token interruption (budget is enforced at the call boundary, KTD4).

**Deferred to Follow-Up Work:**
- `CostBudgetMiddleware` or a `cost_per_1k_tokens` option mapping tokens → currency.
- Strict/warn mode when a budget is configured but the model never reports usage.
- Documentation site page under the LangChain docs repo
  (`langchain-ai/docs`) — separate repo, separate PR.

---

## Risks & Mitigations

- **Provider under-reporting `usage_metadata`** → budgets silently never trigger. Mitigation:
  KTD2 defensive reads + a documented note; strict/warn mode deferred.
- **Perceived overlap with summarization/context-editing** → reviewers may ask "why not
  extend those?". Mitigation: the Problem section frames these as reactive context reducers,
  not enforceable budget guards; this middleware composes with them rather than replacing
  them.
- **Duplicate-of-closed-PRs concern** → maintainers may recall #35381/#35751/#35753.
  Mitigation: the issue explicitly notes those were closed on the issue-first process (no
  technical comments) and this proposal follows the assign-first flow before any PR.

---

## Contribution Process (discussion-first — required)

Per the [Contributing Guide](https://docs.langchain.com/oss/python/contributing/overview)
"Suggest features" section, **new features begin as a forum discussion, not a GitHub
issue**. The hard gate, quoted: *"All pull requests must link to an issue or discussion
where a solution has been approved by a maintainer"* and the contributor *"must be assigned
to that issue before opening the PR."* Bug reports are the issue-first path; features are
discussion-first.

Two valid approval surfaces — the docs prefer the forum for a net-new capability like this:

| Surface | Notes |
|---|---|
| **Forum discussion** (preferred) | https://forum.langchain.com/c/oss-product-help-lc-and-lg/16 — describe use case, value, examples, and test cases; gather community feedback; get maintainer sign-off on the approach. |
| **GitHub feature-request issue** | Also accepted (`blank_issues_enabled: false`, so the `feature-request.yml` template is required). Maintainer assigns you on the issue. |

Sequence:

1. **Search** existing feature requests + the forum to confirm no active duplicate
   (related: issue #35766). Note the prior PRs #35381/#35751/#35753 were closed on process
   (no maintainer assignment), not technical merit.
2. **Open a forum discussion** (or feature-request issue) using the proposal text below.
   All contributions must be in **English**.
3. **Wait for maintainer approval + assignment.** Do not begin a PR before then.
4. **Only after assignment**, open a PR from a fork branch named
   `<github-username>/langchain/token-budget-middleware`.
5. PR title: `feat(langchain): add TokenBudgetMiddleware for token-usage budgets`. First
   line of the body: `Fixes #<issue-number>` (when an issue exists) or link the approved
   discussion. Touch only `libs/langchain_v1`. Run `make format`, `make lint`, `make test`
   before pushing. Include the AI-agent disclaimer.

### Ready-to-post proposal (forum discussion / feature-request)

> Maps onto the issue template's required fields (Feature Description, Use Case) and
> optional fields (Proposed Solution, Alternatives). Nothing here is posted without
> explicit go-ahead.

**Title:** Add `TokenBudgetMiddleware` for token-usage budgets in agents

**Package:** `langchain`

**Feature Description**

LangChain's agent middleware suite can cap the *number* of model calls
(`ModelCallLimitMiddleware`) and tool calls (`ToolCallLimitMiddleware`), but nothing bounds
*token consumption*. I'd like a `TokenBudgetMiddleware` that accumulates token usage across
model calls (from `AIMessage.usage_metadata`) and halts the agent — via `jump_to="end"` or
a `TokenBudgetExceededError` — when a configured budget is exceeded. It would support
independent input/output/total limits at both thread and run scope, with sync and async
hooks, mirroring `ModelCallLimitMiddleware`'s structure and `exit_behavior` contract.

**Use Case**

Production agents can consume a very large token volume within a small number of calls
(context grows with tool outputs and retrieved documents), so a call-count cap doesn't bound
spend or context blowup. `SummarizationMiddleware` and `ContextEditingMiddleware` reduce
context reactively but don't enforce a hard ceiling. Today users hand-roll `before_model` /
`after_model` hooks re-reading `usage_metadata` and managing state manually. A reusable,
provider-agnostic budget guard would cover a common production need.

**Proposed Solution**

```python
from langchain.agents.middleware import TokenBudgetMiddleware
from langchain.agents import create_agent

budget = TokenBudgetMiddleware(
    thread_total_limit=200_000,
    run_total_limit=50_000,
    exit_behavior="end",  # or "error"
)
agent = create_agent("openai:gpt-5.5", middleware=[budget])
```

- `after_model` reads `usage_metadata` off the latest `AIMessage` and accumulates
  input/output/total tokens for thread + run scope (defensive: missing usage = zero
  contribution, never raises).
- `before_model` (with `@hook_config(can_jump_to=["end"])`) checks accumulated usage against
  any set limit; on breach it injects an explanatory `AIMessage` and jumps to end, or raises
  `TokenBudgetExceededError`, per `exit_behavior`.
- State extends `AgentState` with private token-count fields, reusing the same
  `PrivateStateAttr` / `UntrackedValue` channel annotations `ModelCallLimitMiddleware` uses
  for thread- vs run-scoped persistence.
- Scope is token-only; monetary cost (which needs drifting per-model pricing tables) is left
  as a possible follow-up.

**Test cases that should pass**

- Under budget → no action; accumulation is additive across calls.
- Thread/run total limit reached → `jump_to="end"` with a message naming the breached
  limit; `error` mode raises `TokenBudgetExceededError`.
- Independent input-only and output-only limit breaches trigger correctly.
- Missing/`None` `usage_metadata` accumulates nothing and never raises.
- Async hooks match sync behavior; thread scope persists across invocations while run scope
  resets (via `create_agent` + checkpointer).
- Constructor with all-`None` limits or invalid `exit_behavior` raises `ValueError`.

**Alternatives Considered**

- Extending `SummarizationMiddleware`/`ContextEditingMiddleware` — these are reactive context
  reducers, not enforceable budget guards; conflating the two would muddy their purpose.
- A user-maintained custom hook — works but is boilerplate every team re-implements;
  consumption limiting belongs alongside the existing call-count limiters.

**Additional Context**

Related GitHub: #35766 (proactive `ToolCallLimitMiddleware`). Prior PRs #35381 / #35751 /
#35753 attempted this and were closed without maintainer comment — consistent with the
issue-first process (unassigned PRs), not a technical rejection. I'd follow the assign-first
flow before opening any PR.

Evidence of demand for a *built-in* budget guard: a community member published an external
adapter, `token-governor-langchain-middleware` ("a thin budget-window middleware example
before model execution"), discussed in the forum topic
["Three thin runtime-control adapters for LangChain agents: trust gate, budget gate, and
post-run receipt"](https://forum.langchain.com/t/three-thin-runtime-control-adapters-for-langchain-agents-trust-gate-budget-gate-and-post-run-receipt/3123).
That thread is an external-tool showcase (the author explicitly notes it is *not* an
official integration), so this proposal is not a duplicate — it asks for a first-class
middleware in the box rather than an external add-on. The forum topic
["What does recursionLimit actually count in createAgent?"](https://forum.langchain.com/t/what-does-recursionlimit-actually-count-in-createagent-langchain-js/3460)
shows users reaching for consumption-based budgets and finding only call/recursion limits.

*(Drafted with AI-agent assistance; a human will own the PR.)*

---

## Sources & Research

- `libs/langchain_v1/langchain/agents/middleware/model_call_limit.py` — structural template.
- `libs/core/langchain_core/messages/ai.py` — `UsageMetadata` / `AIMessage.usage_metadata`.
- `libs/langchain_v1/tests/unit_tests/agents/middleware/implementations/test_model_call_limit.py`
  — test pattern.
- `libs/langchain_v1/tests/unit_tests/agents/model.py` — `FakeToolCallingModel` (note: no
  `usage_metadata`).
- Related open demand: issue #35766. Prior process-closed attempts: #35381, #35751, #35753.
