# LangChain contribution recon — 2026-06-22

Handoff doc for proposing **`TokenBudgetMiddleware`** to `langchain-ai/langchain`. Captures
the repo recon, the candidate evaluation, the verification trail, and the exact state of the
proposal so a fresh session can resume without redoing exploration.

**Status:** Plan + ready-to-post proposal written. Nothing posted upstream yet. Next
real-world step is the user posting the proposal to the LangChain forum.

---

## Chosen contribution

**`TokenBudgetMiddleware`** — a new agent middleware in the actively-maintained `langchain`
package (`libs/langchain_v1/`) that tracks cumulative LLM token usage across model calls and
halts the agent when a configured budget is exceeded. The consumption-based counterpart to
`ModelCallLimitMiddleware` (which caps call *count*, not *tokens*).

- **Full plan + paste-ready proposal:**
  `docs/plans/2026-06-22-001-feat-token-budget-middleware-plan.md`
- **Depth:** Standard. **Scope:** one package (`libs/langchain_v1`), token-only (cost
  deferred), input/output/total limits at thread + run scope, sync + async, `end`/`error`
  exit behavior.

---

## Repo orientation

- Python monorepo, `uv`-managed. Key packages under `libs/`:
  - `core/` → `langchain-core` (base abstractions; `BaseChatModel`, messages, etc.)
  - `langchain_v1/` → the **actively maintained** `langchain` package (agents + middleware)
  - `langchain/` → `langchain-classic` (legacy, no new features)
  - `partners/` → ~17 provider integrations (openai, anthropic, ollama, groq, …)
  - `text-splitters/`, `model-profiles/`, `standard-tests/`
- Flagship modern API: `create_agent` + a **middleware system**. Middleware hooks:
  `before/after_agent`, `before/after_model`, `wrap_model_call`, `wrap_tool_call` (sync +
  `a`-prefixed async). Base class + decorators in
  `libs/langchain_v1/langchain/agents/middleware/types.py`.
- Repo conventions live in `CLAUDE.md` / `AGENTS.md` (identical): Conventional Commit PR
  titles with required scope, keyword-only new params, type hints + Google-style docstrings,
  unit tests required (no network), one package per PR.

---

## Contribution process (verified against the docs — important)

**Features are discussion-first, NOT issue-first.** Source: Contributing Guide
"Suggest features" (https://docs.langchain.com/oss/python/contributing/overview).

1. Search existing requests + forum for duplicates.
2. **Open a forum discussion** (preferred for new features):
   https://forum.langchain.com/c/oss-product-help-lc-and-lg/16 — describe use case, value,
   examples, test cases. (A GitHub feature-request issue via `feature-request.yml` is also
   accepted; `blank_issues_enabled: false` so a template is required.)
3. **Wait for maintainer approval + assignment.** Hard gate, quoted: *"All pull requests
   must link to an issue or discussion where a solution has been approved by a maintainer"*
   and the contributor *"must be assigned… before opening the PR."*
4. Only then open a PR from a fork branch
   (`<github-username>/langchain/token-budget-middleware`).

PR title: `feat(langchain): add TokenBudgetMiddleware for token-usage budgets`. All
contributions in English. Include an AI-agent-assistance disclaimer.

CODEOWNERS: `.github/` → @ccurme @eyurtsev @mdrxy; `libs/core/` → @eyurtsev;
`libs/partners/` → @ccurme @mdrxy.

---

## Verification trail (why this is a good bet)

- **Gap is real:** no token/cost/budget middleware in the current tree (grep of
  `libs/langchain_v1/langchain/agents/middleware/` — only `summarization.py` references
  tokens, for summarization triggers).
- **Data exists:** `AIMessage.usage_metadata` (`UsageMetadata` with
  `input_tokens`/`output_tokens`/`total_tokens`) at `libs/core/langchain_core/messages/ai.py`.
- **Prior attempts closed on PROCESS, not merit:** PRs #35381 ("add TokenBudgetMiddleware"),
  #35751, #35753 — all closed with **zero maintainer comments** (unassigned drive-by PRs).
  Issue #35752 was closed COMPLETED by its own author, not a maintainer — never shipped.
- **Live demand:** GitHub issue #35766 ("Make `ToolCallLimitMiddleware` proactive via
  `before_model` hook") is OPEN. Forum topic 3123 shows an external `token-governor`
  middleware adapter (author says it's not an official integration). Forum topic 3460 shows
  users reaching for consumption budgets.
- **No competing proposal** to add a built-in version exists on GitHub or the forum.

---

## Implementation map (for post-approval `/ce-work`)

Mirror `ModelCallLimitMiddleware` almost exactly.

- **Template to copy:** `libs/langchain_v1/langchain/agents/middleware/model_call_limit.py`
  (state schema with `PrivateStateAttr` thread fields + `UntrackedValue` run fields;
  `before_model` with `@hook_config(can_jump_to=["end"])`; `after_model` accumulator;
  sync/async delegation; `exit_behavior` end/error; message-builder helper).
- **New module:** `libs/langchain_v1/langchain/agents/middleware/token_budget.py`
  (`TokenBudgetMiddleware`, `TokenBudgetState`, `TokenBudgetExceededError`).
- **Exports:** `libs/langchain_v1/langchain/agents/middleware/__init__.py` (add import near
  line 11, add to `__all__` near line 64, alongside `ModelCallLimitMiddleware`).
- **Tests:**
  `libs/langchain_v1/tests/unit_tests/agents/middleware/implementations/test_token_budget.py`
  (pattern: `test_model_call_limit.py` in the same dir — pass `TokenBudgetState` dicts
  directly to the hooks for unit tests).
- **Test gotcha:** `FakeToolCallingModel` (`tests/unit_tests/agents/model.py`) does **not**
  emit `usage_metadata`. For the `create_agent` integration test, use a fake model that
  attaches `usage_metadata` (extend the fake, or use
  `langchain_core.language_models.fake_chat_models.GenericFakeChatModel`).

Key decisions (full rationale in the plan): token-only for v1 (cost deferred — needs
drifting per-model pricing); defensive `usage_metadata` reads (missing = zero, never raise);
thread persists / run resets via the existing channel annotations; check before / accumulate
after (call-boundary semantics); separate input/output/total limits.

---

## Resume checklist

1. Re-read `docs/plans/2026-06-22-001-feat-token-budget-middleware-plan.md`.
2. Confirm the proposal was posted to the forum and a maintainer approved + assigned it.
   (Re-check #35766 and the forum for any new duplicate before posting.)
3. Fork `langchain-ai/langchain`, branch `<username>/langchain/token-budget-middleware`.
4. Run `/ce-work` against the plan (U1 module → U2 exports → U3 tests).
5. `make format && make lint && make test` from `libs/langchain_v1`; `mypy .`.
6. Open PR: title `feat(langchain): add TokenBudgetMiddleware for token-usage budgets`,
   first body line `Fixes #<issue>` or link the approved discussion, AI-agent disclaimer.
