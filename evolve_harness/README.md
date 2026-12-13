# evolve_harness

`evolve_harness` uses an LLM to evolve Python programs for any problem you define. You write a small problem package that says what the program should do and how to score it. The harness handles everything else: the evolutionary search, prompts, LLM calls, sandboxing, checkpoints, cost tracking and final selection. It runs on the OpenEvolve fork in this repository.

For setup, the full problem contract and the run-directory layout, see [`HARNESS.md`](../HARNESS.md).

## What it does

- **Works for any problem.** You choose a problem with `--problem package.module:PROBLEM`. The problem supplies the task text, the function the model must write, a trusted scorer and, optionally, a one-time final test. A worked example is in `templates/problem/toy_problem`.
- **Separates budgets, validation and rescoring.** `--iterations N` sets the proposal budget. `--validation-seed-interval` controls shared/fresh draws, while `--rescore-on none|validation|league|both` controls retained-program evaluations. For IID fixed-objective search use interval 1 and no rescoring; scores remain noisy estimates and original feedback is retained. Legacy epoch/round/IID commands preserve their old schedules. Seeds are opaque: maps, episodes and task rewards belong to the problem.
- **Supports independently scheduled leagues.** `--league-refresh-interval` controls changes to frozen opponent snapshots, separately from validation draws. Recent/older champions and population draws filter persisted source eligibility before filling slots; stale copies cannot revive an ineligible source. League identity is explicit, never inferred from a seed. Changing opponents can change the objective; fresh validation draws alone do not. A worked example is in `templates/problem/league_problem`.
- **Separates league scheduling, scoring and final selection.** `--league-schedule frozen|island`, `--league-score points|rating`, and `--final-selection native|round-robin` are independent. Supported search combinations are frozen+points, frozen+rating and island+rating. The original `--league-mode` presets keep their defaults; `--league-score rating` alone adds Bradley–Terry scoring to frozen opponents without changing the archive allocation or native final selector. Ratings and/or round-robin selection need the `rating` extra and canonical pair results. Problems may declare one or both seat orders per case; the paired default and existing game IDs are preserved, while previews use the declared counts. See [contracts, defaults and limitations](../HARNESS.md#optional-rating-league).
- **Runs sequentially or in ordered batches.** `--parallel-proposals K` runs up to K island proposals concurrently from the batch-start population. A barrier holds even the first completed result until every batch parent is chosen; results then apply in proposal order. Only configured rescoring/league changes form evaluation barriers; proposal IDs drive checkpoints and resume.
- **Keeps the best programs.** Each island can keep a capped archive of its top distinct programs, also the pool for final selection. Archived elites retain island membership when displaced from a MAP-Elites cell, and capacity eviction prefers non-elites before archived elites. Archive ties are independent of the evaluation schedule: explicit schedules default to keeping the incumbent unless a candidate has a strictly higher score. Refresh reranks both global and capped archives; incumbent protection applies only to ties, and evaluation/opponent slates honor that same tie rule. No confirmation evaluations or confidence adjustment are imposed.
- **Keeps prompts short.** A prompt shows the parent once, up to three alternatives as size-capped diffs, and only safe summary metrics. Labels and per-row results never reach the model.
- **Remembers design notes.** Each reply starts with a short design rationale saved on the child program. A seeded draw per proposal decides whether earlier notes are shown (`--rationale-inclusion-probability`, default 0.5).
- **Writes the first program itself.** The model writes the starting program, with repair attempts if it fails. `--initial-from` reuses another run's start so that several runs share it.
- **Picks a winner on held-back seeds.** Explicitly invalid finalists are excluded with private failure records; infrastructure exceptions still stop selection. The best valid candidate must beat the problem's reference score; otherwise the reference is kept. With neither a valid candidate nor a reference, selection records `kind="none"` and publishes no policy.
- **Runs candidate code in a sandbox.** Code runs under bubblewrap with no network, a read-only filesystem apart from size-limited `/tmp` and `/dev/shm`, and CPU, memory, time and output limits. If the sandbox is unavailable, the run stops instead of running code unsandboxed. An optional check runs the program twice, on shuffled chunks of the data, and requires the two outputs to match.
- **Retries infrastructure failures, not bad candidates.** `--infrastructure-attempts 3` means three total evaluations of unchanged source/seeds, with separate immutable evidence; only after all three fail does the evaluator stop the campaign. Successful/invalid candidates are not retried, and no model repair or score averaging occurs. Individual limits stay fixed; the outer deadline covers the retry envelope. Problems must safely dispose of workers before returning. Legacy continuations retain their former one-attempt policy.
- **Records invocations and can be resumed.** LLM requests/replies, frozen schedules and checkpoints are retained. Every evaluator invocation has a unique private attempt record, even when source/seeds repeat; completed records preserve returned metrics/details, while missing outcomes remain unfinished/unknown. Full observations/traces remain problem-owned and are not automatically copied. Parent traces use scheduling-time snapshots, surviving later eviction. Resume preserves the schedule/context and checksummed attempt history without redoing a prepared refresh. Source drift remains informational, not an automatic rescoring trigger; method changes require a fresh campaign.
- **Calls models through OpenRouter, direct OpenAI, or an optional Pi subscription adapter.** OpenRouter profiles keep their closed routes; direct OpenAI uses `OPENAI_API_KEY`. The opt-in `codex` profile uses Pi's model/OAuth library without a Pi/Codex agent, added agent prompts, tools or global Pi installation. Its Node dependencies install only through an explicit setup command, not Python setup or `uv sync`. Every attempt has content-free usage accounting; unreported dollar charges remain unknown. Direct OpenAI and subscription privacy are account-controlled, not inherited OpenRouter ZDR guarantees. See [direct OpenAI](../HARNESS.md#direct-openai-profiles) and [Pi subscription setup](../HARNESS.md#optional-pi-subscription-adapter). OpenRouter remains the default.
- **Runs the final test once.** `--assess` scores the frozen winner on the problem's final test and refuses a second attempt. It never runs automatically, and is unavailable when selection produced no valid candidate or reference. Changed implementation hashes are recorded rather than rejected; frozen artifact and problem-data checks remain. A changed implementation can make the assessment non-equivalent to the original selection.

## Quick start

```
export PYTHONPATH=templates/problem
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy --iterations 12 --validation-seed-interval 1 --rescore-on none
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy --iterations 12 --validation-seed-interval 1 --rescore-on none --run --llm-config deepseek
```

The first command prints the frozen settings and makes no API calls; add `--run` to start a campaign. Use `--help` with `--problem` to see the problem's own options.

## Modules

| Module | Role |
|---|---|
| `search.py` | Command line, proposal-centric orchestration, final selection, one-time assessment |
| `problem.py` | `Problem` base class, `InvalidCandidate`, problem loading |
| `prompts.py`, `templates/` | Compact prompt builder and the default prompt template |
| `rationale.py` | Design-note parsing and limits |
| `elites.py` | Per-island archive of top programs |
| `league.py` | Champions and explicitly bound frozen opponent snapshots |
| `league_components.py`, `rating_league.py` | Independent component choices/presets and island opponent scheduling |
| `rating_scoring.py`, `ratings.py` | Schedule-independent retained game graph, population finalization and Bradley–Terry fitting |
| `pairwise.py`, `league_selection.py` | Shared canonical pair execution and independently selectable final round-robin |
| `schedule.py` | Independent proposal/validation/league clocks, barriers and legacy normalization |
| `attempts.py` | Immutable private per-evaluation invocation envelopes |
| `initialization.py` | First program: generate and repair, or reuse with `--initial-from` |
| `evaluator.py` | Rebuilds the problem's scorer inside each OpenEvolve worker |
| `resume.py` | Checkpoints, continuations, run locks |
| `journal.py`, `records.py` | Request/response journals, private failure records, hashing helpers |
| `sandbox.py`, `sandbox_bootstrap.py`, `budget.py` | Bubblewrap isolation, resource limits, CPU/time budgets |
| `llm/config.py`, `llm/chat.py`, `llm/openai.py`, `llm/openrouter.py`, `llm/codex.py`, `llm/node/`, `llm/accounting.py`, `llm/profiles/` | Provider-dispatched profiles, API clients, opt-in model-only subscription bridge and usage ledger |
