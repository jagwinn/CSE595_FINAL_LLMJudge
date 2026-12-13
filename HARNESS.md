# evolve_harness

Problem-agnostic evolutionary program search on this OpenEvolve fork. A problem package supplies its task text, trusted evaluator and optional final test; the harness supplies search, prompting, persistence, LLM access and cost accounting.

## Repository layout

| Path | Owner | Contents |
|---|---|---|
| `openevolve/` | upstream | OpenEvolve plus the small hooks listed below; nothing else |
| `evolve_harness/` | this fork | Search machinery (this document) |
| `templates/problem/` | this fork | Copyable problems: `toy_problem` (fixed objective) and `league_problem` (two-player league) |
| `tests/harness/` | this fork | Offline tests: real workers and sandbox, no paid calls |

Backend hooks and small generic corrections:

- `PromptConfig.init_sampler`: picklable factory for the evolution prompt sampler, honored by the controller and spawned workers.
- `PromptSampler.response_metadata`: metadata a sampler extracts from a model reply, stored on the child program; workers also pass the parent's metadata to `build_prompt`.
- Nearby-cell inspiration sampling honors per-dimension bin counts.
- Migration and empty-island program copies retain evaluation artifacts: inline JSON stays byte-identical and file-backed artifacts get independent per-program directories. No artifact names or problem semantics are interpreted; copy failures propagate. Migration persists the copied artifact references, and file copies start their own existing retention period rather than inheriting the source directory's age.
- `Config.raise_on_iteration_failure`: re-raise iteration submission, worker-process, timeout and result-processing failures instead of logging them and continuing.
- `OpenEvolve(result_gate=…)`: an async callable awaited with each completed iteration before its result touches the database, so concurrent controllers can apply results in a fixed order.
- `OpenEvolve(result_finalizer=…)`: an optional synchronous coordinator hook `(iteration, child_program, artifacts)`, after the result gate and before database admission. It may finalize metrics from returned evidence; it never runs in the generation worker. Default `None` preserves upstream behavior. Rating-specific logic stays in `evolve_harness/`.
- `PopulationStrategy.retain_displaced(snapshot, program, island)`: optional bool decision after archive admission, retaining a displaced cell owner's island membership without retaining its old cell. The default `None` preserves upstream replacement behavior. Decisions are detached/read-only, validated, and rolled back atomically on failure; capped-elite retention policy stays in `evolve_harness/elites.py`.
- Worker results carry the scheduling-time parent snapshot to evolution tracing. Admission/eviction can no longer remove a valid proposal's parent trace, and later parent changes do not rewrite the generation context. This only changes trace evidence, not candidate generation or admission.

`git diff $(git merge-base HEAD upstream/main) -- openevolve/` should show only these.

## Setup

Linux with bubblewrap (`bwrap`) is required: candidate code only runs inside the sandbox.

```
uv sync --python 3.12 --extra dev
.venv/bin/python -m pytest tests/harness -q
```

OpenRouter reads `OPENROUTER_API_KEY` (or `OR_KEY`); direct OpenAI reads `OPENAI_API_KEY`. API keys are resolved only when a client is constructed, never serialized into configuration, and dry runs need no key. The optional Pi subscription adapter uses its own private OAuth credential store, described below. Python installation and `uv sync` do not install Node dependencies or invoke npm. The default provider remains OpenRouter.

## Running the toy problem

```
export PYTHONPATH=templates/problem
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy --run --epochs 4 --iterations-per-epoch 3 --max-elites-per-island 2 --llm-config evolve_harness/llm/profiles/deepseek.yaml
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy --pause
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy-2 --resume-from runs/toy --run
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy-2 --assess
```

Without `--run` the command prints the frozen settings and makes no API calls. `--help` together with `--problem` also lists that problem's own options. `--assess` runs the problem's final test once; a second attempt is refused.

## Direct OpenAI profiles

`--llm-config PATH` accepts a native OpenAI profile as well as the existing OpenRouter format. `evolve_harness.llm.config.load_llm_config` selects OpenRouter when the profile contains an `openrouter` mapping; otherwise it validates a direct OpenAI `llm` mapping. One profile uses one official endpoint across generation and evaluator models; arbitrary gateways, Azure endpoints and the Responses API are not added by this change. Replace `YOUR_OPENAI_MODEL` with a native model ID available to your account (not an OpenRouter `openai/...` slug):

```yaml
llm:
  api_base: https://api.openai.com/v1
  models:
    - name: YOUR_OPENAI_MODEL
      weight: 1.0
  temperature: null
  top_p: null
  max_tokens: 8192
  timeout: 600
  retries: 2
  retry_delay: 5
  # Optional; include only if supported by the chosen model:
  # reasoning_effort: high
```

Select that file with `--llm-config /path/to/openai.yaml`; keep `OPENAI_API_KEY` in the environment, never in YAML. `max_tokens` is the configured output budget and is sent as native `max_completion_tokens` (including reasoning tokens). Unlike OpenRouter, OpenAI exposes no equivalent public endpoint-capability discovery, so choose a model-compatible budget and parameters; invalid requests fail rather than silently changing the model or settings. Explicit null sampling parameters are omitted, including after upstream defaults/model inheritance or configuration reconstruction; the provider factory retains that omission. Upstream's model-specific reasoning behavior is retained; a configured/generated `seed` is best-effort, not a determinism guarantee. Manifests identify the API service/endpoint; the content-free ledger records the actual non-content request parameters, request/completion IDs and system fingerprint when reported.

Direct requests send `store=false`, with no OpenRouter provider/reasoning/session fields. **This is not a ZDR guarantee:** retention is governed by the OpenAI account/project controls. Both transports use cancellable async requests, one backend retry layer (SDK retries disabled), credential-redacted errors and a durable per-attempt usage ledger. Direct OpenAI normally returns token usage without a per-response USD charge; costs remain unknown, not zero, and no token-price estimate is substituted. Official references: [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [reasoning models](https://developers.openai.com/api/docs/guides/reasoning), and [data controls](https://developers.openai.com/api/docs/guides/your-data). Offline transport checks are complemented by a subsequently user-authorized native Luna connectivity message; other models/accounts still require model-specific compatibility checks.

## Optional Pi subscription adapter

Select `--llm-config codex` to use a ChatGPT/Codex subscription through Pi's model/OAuth library. This is a **model-only** adapter, not the Pi or Codex agent: it supplies the harness's system/user messages directly, loads no `AGENTS.md`, skills, extensions or conversation history, declares no tools and executes none. It needs neither a global Pi CLI nor the official Codex CLI/SDK. OpenRouter and direct OpenAI are unchanged.

This route is strictly opt-in. Install Node.js 22.19+ with npm yourself, then explicitly install the bridge's pinned dependencies and sign in:

```bash
.venv/bin/python -m evolve_harness.llm.codex setup
.venv/bin/python -m evolve_harness.llm.codex login
# Headless alternative; requires device login to be enabled for your account:
.venv/bin/python -m evolve_harness.llm.codex login --device-code
.venv/bin/python -m evolve_harness.llm.codex status
.venv/bin/python -m evolve_harness.llm.codex models
```

`setup` runs `npm ci` only inside the optional bridge directory; nothing installs npm or these dependencies during Python setup, import, configuration preview or use of the other providers. Login prints an OpenAI authorization URL (or device code); browser login also accepts a pasted redirect URL. Login/status/models do not send an inference request; `status` checks local OAuth configuration, not whether OpenAI will currently accept it. Available model IDs and catalog output limits come from the pinned library; subscription/account eligibility may further restrict them. The bundled profile selects `gpt-5.5`; copy it to choose another native model ID from `models`.

```bash
export PYTHONPATH=templates/problem
.venv/bin/python -m evolve_harness --problem toy_problem.problem:PROBLEM --output runs/toy-codex --llm-config codex
# Add --run only when ready to consume subscription allowance.
```

A profile selects `llm.provider: pi_codex`; generation and evaluator models must all use that provider and the fixed official subscription endpoint. This deliberately uses the same `openai-codex` transport as graphagentmemory. The pinned Pi library labels that transport legacy; it is third-party subscription integration, not a guarantee of future endpoint availability or exemption from OpenAI's account/access rules. No alternate endpoint, API-key authentication, model substitution or API billing fallback is allowed. Missing OAuth, quota and authentication failures stop the run instead of silently switching providers.

OAuth credentials are stored separately from Pi, normally at `$XDG_STATE_HOME/evolve-harness/codex-auth.json` (default `~/.local/state/evolve-harness/codex-auth.json`). `EVOLVE_CODEX_AUTH_FILE` can explicitly choose another private location. Files must be owned by the current user with mode `0600`; their parent directory must be owned by that user and not writable by others. Newly created application directories use `0700`. Do not put credentials or this file in profiles, run directories, logs or source control. Pi owns login and token refresh; our store atomically persists rotated tokens and locks refresh across worker processes. Cancelling a request allows up to 20 seconds for cleanup so an already-started token refresh can persist. `logout` removes the local credential only; it does not revoke access at OpenAI:

```bash
.venv/bin/python -m evolve_harness.llm.codex logout
```

Output length and sampling are **provider-controlled**. The adapter uses the provider/model limit, recording Pi's catalog `maxTokens` as `provider_output_cap` with `output_limit_source=provider`; it does not impose a smaller harness cap or claim that the catalog value is a verified live server limit. Leave `max_tokens`, `temperature` and `top_p` omitted or null in this profile. The transport does not send a custom `max_output_tokens`, and seed is not forwarded. `reasoning_effort` is validated against the selected model at request time rather than silently clamped. Timeout and the configured backend retry policy still apply; Pi's internal inference retries are disabled. Truncated, empty or tool-call replies are unusable proposals; provider/transport failures can retry, but quota/authentication failures cannot. The existing generation journal still records the supplied prompts and replies; the bridge creates no additional agent sessions or transcript files.

The content-free ledger retains raw provider token/cache counters, including counters returned with an unusable reply. Pi's catalog-based dollar estimates are discarded: actual subscription charges remain unknown, not zero. Subscription access is not an OpenRouter ZDR guarantee; retention and privacy depend on the ChatGPT account/plan settings. Harness provenance includes the bridge sources and dependency manifests/lockfile, never installed `node_modules` or credentials.

Offline Node transport and refresh checks run within `pytest tests/harness/test_codex.py` when the optional bridge dependencies are installed; otherwise only those Node checks skip. No test performs a real login or paid/subscription inference.

## Independent scheduling controls

Use `--iterations N` for a direct proposal budget. Initialization, retained-program evaluations and final selection are separate from those N proposal slots; invalid/no-change proposals still consume a slot. Configure three independent policies:

| Option | Meaning with `--iterations` |
|---|---|
| `--validation-seed-interval N` | Proposals sharing a seed set; default 1 |
| `--rescore-on none\|validation\|league\|both` | Events that re-evaluate retained programs; default `none` |
| `--league-refresh-interval N` | Proposals per frozen opponent snapshot; required for league problems, otherwise forbidden |
| `--archive-ties incumbent\|source` | Archive tie policy, independent of the evaluation clocks; default `incumbent` |

Fixed-objective IID example, preview only:

```bash
PYTHONPATH=templates/problem .venv/bin/python -m evolve_harness \
  --problem toy_problem.problem:PROBLEM --output runs/toy \
  --iterations 60 --validation-seed-interval 1 --rescore-on none \
  --num-islands 3 --parallel-proposals 3 --max-elites-per-island 2
```

For a league, add its explicitly chosen `--league-refresh-interval L` and, when desired, `--rescore-on league`. Validation draws can change every proposal without changing the opponents or refreshing the archive each time. The problem owns what seeds mean; the harness does not know about maps, episodes, decision counts or task-specific rewards.

Initialization uses seed 42; explicit proposal window j uses seed 43+j. Final selection uses its separate common seeds (100042+). Search/final seed overlap is rejected. `evaluation_schedule` freezes the resolved budget, clocks, rescoring trigger and tie rule. Each evaluation records its seeds, sample index, proposal index and explicit league snapshot ID/source hashes where applicable. `fitness_epoch` is a legacy public validation-sample label, not a league index. `fitness_is_stale` marks a different opponent snapshot, or an old validation set when validation-triggered rescoring is configured; different IID draws of a fixed objective alone do not make scores stale. Stale programs remain eligible.

**Compatibility:** old `--epochs`, `--iterations-per-epoch` and `--validation-mode` commands still normalize to the same schedules/seeds and artifact grouping. Legacy round mode shares seed 42+i and refreshes at boundaries; legacy IID mode uses fresh per-proposal seeds with no refresh, as before. Do not mix `--iterations` with explicit legacy budget/mode flags; independent scheduling controls require `--iterations`. Legacy IID-plus-league remains rejected: use explicit independent controls instead. Legacy archive tie defaults remain source-order for round mode and incumbent-preserving for IID mode. No existing default command is silently switched to another method.

## What a campaign does

- **Proposal-centric execution.** The main loop consumes the resolved schedule and global proposal IDs, not nested epochs. A seed change only blocks a batch when it triggers rescoring; a league update always waits for the preceding batch before selecting/freezing opponents. Optional `--refresh-elites-per-island` limits which programs are re-scored (requires a capped elite archive and a non-`none` trigger); without a cap the whole retained population is refreshed.
- **Strictly sequential proposals by default.** One iteration per controller: the next parent is chosen only after the previous result is in. Islands are visited round-robin.
- **Optional proposal batches** (`--parallel-proposals K`, at most the island count). Up to K proposals on distinct islands run at once. Every result gate, including the first controller's, waits until all batch parents have been selected. Results then enter in proposal order, not completion order; an already-completed first future cannot alter a later parent. Existing caller gates are retained and a failed predecessor prevents later result application. Checkpoints, pauses and failures are per batch; a failed/uncommitted batch is retried from its checkpoint. Recorded attempts survive even when their population updates are discarded. Refresh/final selection also evaluate up to K programs concurrently. Compare experiments at equal proposal budgets, concurrency and schedule. `epoch_N` directories remain compatibility labels: explicit schedules and legacy IID use `epoch_0`, while legacy rounds preserve their original grouping. They no longer determine evaluation conditions.
- **Elite archive** (`--max-elites-per-island`): distinct sources per island by measured fitness; also the final candidate set. With `--archive-ties incumbent`, a strictly higher score replaces the full island's worst elite and ties retain incumbents through archive rebuilding/final shortlisting. Global archives also rerank after refresh: only equal-score incumbents are protected, not worse scores. Capped refresh slates, island entry opponents and island tournament slates use the same configured tie rule. Capped elites retain island membership when a better program takes their MAP-Elites cell, provided they still qualify for the archive. Capacity eviction prioritizes non-elites before archived elites, retaining the existing cell-diversity preference among non-elites; the global cap and protected incoming/global-best rules still apply. No incumbent confirmation, score averaging or confidence adjustment is added. The broader live population can contain non-elites. Without an elite cap, `--retain` selects final shortlist leaders; legacy rounds additionally preserve leaders at each old round boundary.
- **Compact prompts.** The full parent once, up to three deduplicated alternatives as byte-capped diffs, source-size allowance, and only allowlisted metrics (fitness, archive coordinates, validity, score age). A problem may also return evaluation feedback (below), shown for the parent only.
- **Design-rationale memory.** Every reply must start with a short `<design_rationale>` note, stored on the child. `--rationale-inclusion-probability` (default 0.5) is one seeded draw per proposal that shows or hides all inherited notes together.
- **Initialization.** The model writes the first program from the problem's API description, with up to `--initialization-attempts` repairs; `--initial-from` instead re-scores a prior run's initialization so several runs share one start.
- **Final selection** on three held-back seeds (100042+). Explicit `InvalidCandidate` failures are retained privately under `final_selection/SOURCE_SHA/failure/`, scored 0 and excluded; other evaluator exceptions still abort. The best valid candidate must beat the problem's `reference_score`, otherwise the selection is the reference. If there is no valid candidate and no reference, `selection.json` records `kind="none"`, no policy file is published and `--assess` refuses to consume the final test.
- **Leagues (two-player problems).** The initial snapshot uses trusted bootstrap opponents. At each league-update boundary, crown the top `--league-champions-per-round` (default 2) distinct eligible sources evaluated against the closing snapshot, regardless of their validation draws or islands. Freeze recent champions (default 4), seeded older champions (default 2) and population draws (default 2), using the existing membership rules. `LeagueEvaluator` binds that snapshot explicitly; it never derives league identity from a validation seed. Rescore only if the selected trigger requests it. Different leagues can represent different objectives even when validation instances are IID; never silently describe old-opponent scores as current. Final selection uses a separately frozen final league and common final seeds. Checkpoints store the active evaluation context, champions and snapshots.
- **Opponent eligibility.** Before filling new champion/population slots, the league filters the latest known source-level validity/`opponent_eligible` observations and backfills from remaining eligible sources. Health is recorded before candidate admission/eviction and retained in `league.json`, including across resume. Observation age is the global evaluation proposal index; an older migrant cannot revive a failed source, equal-age disagreements are ineligible, and a strictly newer clean evaluation can restore eligibility. Rated schedules also supply their complete source-level observations, covering evicted and bootstrap players. Known-ineligible bootstraps are not reused; with no eligible fallback the run stops. Existing frozen snapshots are never rewritten by a later failure. Legacy checkpoints lacking health records can recover only observations still available in the population/scorer, not unavailable historical failures.
- **Bounded infrastructure attempts.** `--infrastructure-attempts` defaults to **3 total evaluations**, initial plus two retries, on unchanged source/seeds/opponents; only unscored evaluator failures retry. Invalid candidates and successful scores never retry, and no policy repair, averaging or model call is introduced. Each invocation has an independent private record linked by attempt ordinal/limit/`retry_of`; all three failing produces `FATAL.json` and stops without consuming the slot. The proposal envelope includes all evaluation attempts plus separate LLM attempts; individual evaluation limits do not grow. Problems must dispose of unsafe workers before returning/raising. Raw unexpected harness-worker death or an outer deadline still stops, since the callback may be unavailable to retry; problem-owned isolation must convert recoverable episode outcomes before that boundary. Resume inherits this setting; legacy manifests retain one attempt, and changing the count requires a fresh campaign.
- **Records.** LLM requests/responses and the API cost ledger remain separate from evaluator invocations. Every campaign evaluator call (initialization/reuse, proposal, refresh, final selection, assessment) gets a unique `evaluation_attempts/attempt-*/` directory with `request.json`, source, and `outcome.json` or private failure details. Repeated source/seed identities never overwrite one another. Outcomes retain the evaluator's returned metrics/details before prompt truncation; `complete` means returned, not necessarily admitted or task-successful. Requests without outcomes are unfinished/unknown, not manufactured successes or failures. Known environment credentials are redacted; redacted source is explicitly marked and its original hash retained. These generic envelopes do not copy or make immutable a problem's externally referenced full observations/traces: problems still own that evidence. `records.save_json()` remains an atomic last-replacement-wins helper; uniqueness comes from per-invocation directories.
- **Continuations.** `--resume-from` inherits the resolved schedule, active evaluation context and original scores; a prepared refresh or league transition is not repeated after its checkpoint. Legacy manifests/checkpoints are normalized without rewriting ancestors. Schedule/tie changes require a fresh campaign, even with `--accept-protocol-change`; that flag governs the existing elite-cap/refresh-limit/final-policy migrations and explicitly declared opaque `execution_protocol` changes. Generic evaluation-attempt history is checksummed and copied into continuations, including unfinished attempts. Source hashes remain informational; no source-drift-triggered fitness verification or implementation gate is reintroduced.
- **Assessment provenance.** `--assess` permits changed implementation sources and records current `code_provenance` and `changed_implementation` in both the one-time start marker and final assessment. Frozen manifest, selected-policy, LLM-config, problem data/environment and lineage integrity checks remain. Source changes can alter evaluation semantics: hashes no longer guarantee that resumed historical scores or final assessments came from the same implementation as selection.

## Optional rating league

Opponent scheduling, search scoring and final selection are independent components. `--league-mode frozen` remains the default preset (`frozen` schedule + `points` scorer + `native` final selection); `--league-mode rating` preserves the original island-rating preset (`island` + `rating` + `round-robin`). Explicit component flags override the corresponding preset choice, not the other components. Objective problems and default frozen-league campaigns do not change.

| Option | Choices and meaning |
|---|---|
| `--league-schedule` | `frozen`: shared champion/population snapshots; `island`: local entries and staged cross-island tournaments |
| `--league-score` | `points`: existing problem-owned aggregate score; `rating`: shared source-keyed Bradley–Terry scorer |
| `--final-selection` | `native`: existing problem evaluator against a final frozen pool; `round-robin`: fresh held-back pairwise rating tournament |

Supported search combinations are **frozen+points**, **frozen+rating**, and **island+rating**. Island+points is rejected because unlike opponent pools do not provide directly comparable raw scores. Either final selector works with each supported combination. For example, `--league-score rating` alone changes the default frozen league's scorer, not its opponent schedule, archive allocation, or native final selector.

Rating scoring and/or round-robin selection require `supports_rating_league = True`, canonical pair execution and the optional SciPy extra. An aggregate `combined_score` cannot be converted into a rating. The numerical fit lives in `ratings.py`, retained graph/projection/population finalization in `rating_scoring.py`, island scheduling in `rating_league.py`, common pair execution in `pairwise.py`, and the reusable final tournament in `league_selection.py`. `league.py` still owns the original frozen membership rules; there are no new upstream hooks for this modularization.

Install the optional optimizer and preview the sandboxed RPS template (no inference):

```bash
uv sync --extra dev --extra rating
PYTHONPATH=templates/problem .venv/bin/python -m evolve_harness \
  --problem league_problem.problem:PROBLEM --output runs/rating-preview \
  --league-schedule frozen --league-score rating --final-selection round-robin \
  --iterations 12 --league-refresh-interval 4 --rescore-on none \
  --num-islands 2 --parallel-proposals 2 --max-elites-per-island 6
```

### Defaults and incentives

- Reuse 2 islands, population capacity 24, existing migration, behavior dimensions and the **actual active sampler**: 20% uniform island, 70% uniform archive with island preference, 10% fitness-weighted island sampling. Parents are not archive-only.
- Only the **island schedule** defaults to a per-island elite cap of `ceil(12 / num_islands)` (6 for 2 islands); explicit `--max-elites-per-island` overrides it. Rounded allocation can exceed the old total capacity of 12 when the island count does not divide 12. Switching the frozen scorer to ratings leaves its existing global archive/shortlist policy unchanged; use the same explicit caps across comparison arms.
- Both schedules keep 4 recent champions, 2 older champions, 2 population draws and 2 globally crowned champions. Only the island schedule uses `--rating-top-k 2` and `--no-rating-history`; supplying these controls to frozen scheduling is rejected. Historical/population opponents face island representatives, not a mandatory all-background round-robin. Disabling island history removes historical search slots, not population draws, retained games or the independent native final selector's history. Bootstrap opponents remain the fallback when no eligible generated opposition exists; none have fixed ratings.
- `--league-refresh-interval` uses the existing proposal clock; legacy round budgets also work. **Frozen scheduling** preserves `--rescore-on none|validation|league|both` and optional retained-elite refresh limits for either scorer. With ratings, these controls request additional retained-program games; they do not control mandatory fitting of new results. `none` still updates all inferred ratings and reprojects them when the frozen pool changes. **Island scheduling** owns retained play through its tournaments, so only `none` is accepted and partial-refresh limits are rejected. Legacy frozen rounds retain their normal refresh triggers; explicit `--iterations` still defaults to no retained refresh. After the proposal budget is exhausted, final selection replaces an additional search refresh.
- `--rating-prior-sigma 2` gives all latent strengths the same weak Gaussian prior. SciPy fits the connected graph of all retained games, including evicted sources. The prior does not substitute for missing cross-island connectivity. New islands compare against an already connected source.
- Frozen ratings project onto that window's distinct frozen opponents; island ratings project onto representatives plus participating background opponents. Membership is fixed between schedule changes, **not the opponents' ratings**. Fitness is the mean logistic expected score against the common pool, with an unplayed neutral 0.5 self-term. Every source uses the same denominator; migrant copies share ratings, evidence and scores. New games update all live fitness and rebuild indexes without replaying nonparticipants.
- Local competition rewards beating nearby successful programs; cross-island and historical opponents test transfer and regression. Scalar ratings can obscure strategic cycles and do not measure exploitability or absolute strength. Stage records keep predictions made before new cross-island games. Complexity bins are not proof of strategic diversity; runtime below the execution deadline is not rewarded.

The preview reports canonical-game upper bounds appropriate to the selected components: entry/retained refresh for frozen ratings, local/cross/background stages for islands, and round-robin final games. Native aggregate evaluator game counts are explicitly unknown rather than guessed from the pair interface. Counts use the problem's declared seat count per case (both by default); actual unique-source counts and cache reuse reduce them, while retries can add executions. `games_per_pair_per_search_seed` distinguishes actual scheduled games from case counts. Matching participant defaults does not match total environment cost. The problem owns episode/opening counts; there is no backend-wide default of eight openings.

### Pair interface

A rating-capable `Problem` supplies:

- `rating_protocol(settings) -> dict`: JSON execution/scoring rules not already in frozen settings/provenance, including relevant rule/engine variants, resource limits and randomness/opening controls.
- `rating_cases(settings, seeds, *, phase="search") -> list[dict]`: distinct JSON cases; `phase="final"` permits a larger final comparison. The default is one `{"seed": seed}` case per harness seed. Cases must identify actual openings and independent policy-randomness replicates where applicable; seeds alone do not randomize a deterministic game.
- Optional `rating_seat_count(settings, case) -> int`: exact games per distinct source pair for that case, **1 or 2**, default 2. It is independent of future source identities, so preview budgets remain valid; it can vary by case/phase.
- Optional `rating_seat_orders(settings, pair, case) -> list[list[str]]`: `pair` is the two source hashes in ascending order, independent of caller direction. Return exactly the declared number of distinct permutations of those hashes; the default returns both orders. The problem owns fixed/random/role-specific assignment and must be deterministic in settings/pair/case. Freeze any nondefault algorithm and randomness controls in `rating_protocol`/settings. Repetitions require distinct cases, not repeated orders.
- Its evaluator's `play_pairs(jobs, context) -> list[dict]`: execute **only the supplied jobs**, using the problem-owned sandbox/resource boundary. `make_final_evaluator` can supply another executor for final selection.
- Optional `rating_reference(settings) -> str | None`: actual reference source for **round-robin selection**, not a numeric score threshold. Default is no reference gate. That selector rejects a numeric `reference_score` without an actual rating reference. Native final selection independently retains the existing numeric `reference_score` rule, including after rating-based search.

Each job contains `game_id`, ordered `players=[source_sha256_0, source_sha256_1]`, a `sources` hash-to-code mapping, `case`, and `protocol_id`. The backend validates and materializes the problem-declared seat orders, skips self-matches, and hashes ordered players/case/protocol for identity. Entry games, frozen retained refresh, island local/cross games and held-back round-robins all use the same hooks. Reversed/duplicate input pairs do not change seating or add games. No game-specific colour policy lives in the backend. The low-level `game_jobs(..., problem=problem, settings=settings)` opts into these hooks; omitting the optional arguments retains the original both-seat behavior and game identities. Return exactly one row per requested job:

```python
{
    "game_id": job["game_id"],
    "score": 1.0,  # player 0's canonical win/draw/loss: 1, 0.5, or 0
    "termination": "completed",
    "player_metrics": [
        {"valid": 1.0, "opponent_eligible": 1.0, "behavior_measure": 0.2},
        {"valid": 1.0, "opponent_eligible": 1.0, "behavior_measure": 0.7},
    ],
    "evidence": {},  # optional problem-owned private JSON evidence/reference
}
```

Behavior measures are game-weighted means; validity/eligibility aggregate by minimum. Do not return backend-owned fitness/currency fields as player metrics. Use `valid=0` for structural rejection and `opponent_eligible=0` for attributed runtime faults that forfeit a game without making the program structurally invalid. A structurally rejected entry is not admitted; a previously accepted opponent becoming structurally invalid aborts the tournament rather than publishing mixed fitness. Final selection excludes structurally invalid finalists. Attributed runtime faults remain forfeited losses rather than automatic winner disqualification; no additional zero-runtime-fault selection gate is imposed. Normal timeouts/illegal moves require seat-symmetric, attributed outcomes, never a candidate-relative truncation rule. Unattributed batch/sandbox failures are infrastructure failures, retried on unchanged inputs; a pair evaluator must not invent a winner or raise an unattributed `InvalidCandidate` to blame one scheduled player.

The RPS template uses match wins over 60 rounds (rather than the frozen mode's per-move points), a fresh sandbox per game, and 100 ms deadlines for source loading and each move. A failed batch retains already returned games in private failure details, not in the scored ledger. Attributed runtime faults forfeit; an unclassified sandbox death remains infrastructure failure. Both players still share that game's process: host isolation is not player isolation. This template is a pipeline fixture, not strength evidence.

### Ordering, evidence, and final selection

Workers return validated per-game evidence and an explicitly provisional bridge score. The coordinator's result finalizer merges that evidence and fits ratings **after** the ordering gate, **before** admission. Provisional scores never become parent-selection fitness. Failed fits/batches do not advance the campaign checkpoint. A checkpoint atomically commits the population, opponent schedule in `league.json`, and optional search scorer in `rating.json` (sources, games, strengths, pool and direct-game contexts). Points search with round-robin final selection has no search rating state. Prepared pool refreshes/tournament stages survive resume without repeating their games. `league_components` records the resolved choices, not just a preset name. Resume rejects changed scheduling/scoring/selection components; old manifests without that field resolve to their original presets. Original combined island-rating checkpoints are read without rewriting ancestors and separated in the next checkpoint. Declared scorer/execution settings remain frozen; preview budget estimates are informational, not protocol settings.

Committed game identities are reused, not re-executed or counted twice. Concurrent identical jobs can execute before either commits; equal outcomes are one observation and conflicting outcomes stop with a reproducibility error. Failed/uncommitted attempts can execute again on retry/resume, with their private invocation records retained. Implementation source hashes remain informational, as in frozen mode; undeclared execution changes can make old cached games and new outcomes incomparable. Start a fresh campaign when semantics change. Search records are not complete audited replay bundles.

`rating_revision`, the last direct sample (`fitness_epoch`), and `rating_games` are distinct prompt fields. A current inferred rating does not claim new direct evidence. `rating/snapshots/` contains immutable scheduling views; checkpointed stages retain game IDs, pre-cross predictions and invocation references.

Final candidate shortlisting stays shared: `elites.final_sources` with a cap, otherwise the existing `--retain`/legacy-round shortlist. **Round-robin selection**, available after either scorer and either schedule, uses disjoint held-back cases and a fresh fit with no search-game/strength carryover. An actual reference participates normally; ties retain it. A singleton shortlist without a distinct reference uses explicitly recorded bootstrap support without imposing a gate. With no valid candidate/reference, selection is `none`. Final state is hashed in `rating/final.json`. **Native selection** always calls the problem's original aggregate evaluator against a final champion/population pool, with its numeric reference rule; it does not apply the search rating scorer to final results. After island search, it crowns the closing live population before freezing that pool. External `--assess` stays separate and one-time.

For scoring comparisons, hold `--league-schedule frozen` and the final selector fixed, and vary `--league-score`. For scheduling comparisons, hold `--league-score rating` and the final selector fixed, and vary the schedule. Match elite caps, source/runtime contracts and total game/LLM budgets, not just iterations. The RPS template's native points and canonical match wins are different objectives, so it is a pipeline fixture rather than a pure estimator ablation; adapters must align the payoff target for that scientific claim.

**Capped-elite membership verification (2026-11-08 UTC):** a real Go campaign exposed cell replacement removing a still-qualified elite from its island; subsequent per-island archive rebuilding and final shortlisting dropped it. Default capacity eviction could also remove archived non-cell owners before weaker cell owners. The optional generic retention hook and harness-owned elite-first eviction fix both paths without changing uncapped/default population behavior, rating fits, quotas, the parent-sampler mixture/algorithm or final-selector scoring. Retained membership and the resulting per-source sampling probabilities do change. Cached admissions 46–48 and 49–51 reproduce each lost Sol elite with old hooks and preserve it with the fix, including checkpoint reload, without executing policies or games. Historical memberships, policies, selections and scores remain unchanged; old inactive records are not automatically resurrected, and this is not a counterfactual full campaign or evidence of greater playing strength. Existing backend suite **714 passed + 68 subtests**, two existing warnings; targeted population/search/rating suite **46 passed + 2 subtests**; BGLLM harness smokes **12 passed**. The fix added/modified no automated tests and required no new inference or external evaluation games. Evidence: `../bgllm/runs/diagnostics/go-selection-coverage/`; `openevolve/population.py` is now included in harness provenance.

**Flexible-seating verification (2026-11-07 UTC):** existing non-integration backend suite **714 passed + 68 subtests**, two existing warnings; BGLLM OpenSpiel suite **60 passed/14 skipped**. No tests were added or modified for this change. One-off checks verified legacy job identity equivalence, declared-count/permutation validation, pair/case-order invariance, phase-specific counts, cache hits, frozen-refresh routing and old paired-Go continuation. A real-sandbox, mocked-inference Go run exercised three islands, random seating, prepared-stage pause/resume and fresh final selection: **57 search games, 9 final games**, exactly three per distinct pair/search seed and three per final pair. Logs/artifacts: `../bgllm/runs/diagnostics/flexible-seating/`. Go-specific colour randomness is implemented by BGLLM, not this backend. No paid inference or campaign launch with a real model.

**Historical offline verification (2026-11-06):** after the inline review fixes, the complete non-integration backend suite passes **707 tests plus 65 subtests** (two existing suite warnings); BGLLM's existing frozen-league/objective cross-layer smokes pass **2 tests**. `runs/diagnostics/league-review-fixes/` retains the current logs. Regressions cover better-score archive replacement with incumbent ties, immediately ready results waiting for every parent, champion health/backfilling across eviction/resume, and consistent island/refresh tie slates. The earlier **703-test** modular result and crossed-selector/legacy-upgrade/no-SciPy/synthetic-reference checks remain under `runs/diagnostics/modular-league/`; the **700-test** rating-only result remains under `runs/diagnostics/rating-league/`. Synthetic checks are interface evidence, not game-strength evidence. No paid/subscription inference or Go integration is implied.

## Writing a problem

Copy `templates/problem/toy_problem`, rename it, and edit. Subclass `evolve_harness.problem.Problem` and expose an instance as `package.module:ATTRIBUTE`:

| Member | Meaning |
|---|---|
| `name` | Short name; prefixes the session ID |
| `entrypoint` | Required top-level function as shown to the model, e.g. `features(x)` |
| `max_source_bytes` | Source-size cap, shown in prompts and enforced |
| `feedback_max_bytes` | Default UTF-8 feedback-text allowance (4,000); `--feedback-max-bytes` overrides it for a fresh campaign |
| `archive_dimensions` | Metric name -> bin count for the MAP-Elites grid |
| `reference_score`, `reference_label` | Fitness the winner must beat; `None` disables the gate |
| `evaluation_timeout` | Wall seconds for one trusted evaluation |
| `template_dir` | Optional directory with your own `diff_user.txt` |
| `add_arguments(parser)` | Problem CLI options; their values are the frozen settings |
| `system_message(currency)` | Task and candidate API; include the given score-comparability sentence |
| `make_evaluator(settings, evidence, *, attempts=None)` | Object with `evaluate(code, seeds) -> (metrics, details)`; use `attempts` for bounded private failure records, never model feedback |
| `make_final_evaluator(settings, evidence)` | Optional evaluator for final selection on the held-back seeds, e.g. with more episodes per seed; `None` (default) reuses the search evaluator |
| `describe`, `provenance` | Facts and data hashes frozen into the manifest |
| `execution_protocol(settings)` | Opaque JSON execution rules (default `{}`); frozen in manifests/worker contexts; changed continuation rules require `--accept-protocol-change` |
| `source_files()` | Problem sources hashed into run provenance; defaults to the files directly in the package |
| `league` | Two-player problems only: a `LeagueSettings` default; `None` (the default) means a fixed objective |
| `bootstrap_opponents(settings)` | League problems: trusted opponent sources for round 0 and any round without an eligible generated opponent |
| `assess(output, manifest, code)` | Optional one-time final test |

Evaluator rules:

- `metrics` must contain `combined_score` in (0, 1], higher is better, plus every archive dimension. Returned metrics/details must be JSON-compatible; the backend records them privately. Only allowlisted metrics and bounded `details["feedback"]` reach prompts. Keep losses, labels and full per-row evidence problem-owned. Evaluator signatures and the optional factory `attempts` argument are unchanged; generic invocation recording does not require problem changes.
- Optional `details["feedback"]`: short text the problem generates from the evaluation, such as execution facts on the validation seeds. Its positive integer UTF-8 byte allowance comes from `Problem.feedback_max_bytes` (generic default 4,000, `FEEDBACK_MAX_BYTES`) or `--feedback-max-bytes`. The resolved value is frozen in the manifest/proposal contexts and bound on a run-local problem copy, so an evaluator can format to `self.feedback_max_bytes` without mutating its module singleton. The same limit applies at initialization/reuse, evaluator artifact conversion, refresh and worker prompt rendering. Legacy manifests retain 4,000; continuations reject a changed limit rather than rewriting prior feedback. The bounded text is stored as the program's `feedback` artifact by the evaluator callback, initialization, and refresh (a round refresh replaces it; unrefreshed programs then lose it; IID mode retains original feedback because it performs no refresh). Migration preserves this artifact and any associated evaluation references without re-evaluation, including through checkpoint reload and worker snapshots. File-backed copies do not share mutable storage with their source. This does not reconstruct artifacts already missing from historical programs. It reaches the prompt only when that program is the parent, under "Evaluation Feedback" marked as data. Include only facts the trusted evaluator observes, never candidate-controlled text or held-out data. Problems that return none are unaffected.
- Raise `InvalidCandidate` for a candidate fault (scored 0, not a parent or final winner). Other evaluator exceptions are infrastructure failures, retried up to the frozen total-attempt count before stopping without a score. Final selection handles invalid candidates individually and retains their private exit details/worker output; these records are not prompt artifacts.
- League problems implement `evaluate(code, seeds, opponents)`, where `opponents` lists `{"source_sha256", "code"}` entries. Opponents are untrusted generated code (except bootstrap opponents): run them only inside the sandbox. A metric `opponent_eligible` of 0.0 keeps a valid program out of every league, for example after timeouts or invalid moves that do not invalidate it. The template runs a whole match in one sandbox, so players can inspect each other; isolating players from each other is not implemented.
- A seed means one validation split of your choosing; the same seeds must give the same splits.
- With `--parallel-proposals` above 1, `evaluate` runs concurrently: proposals in separate worker processes, refresh and final selection in threads of the campaign process. Concurrent calls must not share a single-use external resource such as a game server.
- Run candidate code only through `evolve_harness.sandbox`: `run_isolated` executes your trusted worker on a JSON payload, and `map_records` adds a two-pass, shuffled, chunked determinism check for record-to-feature-vector programs. `SandboxLimits.terminate_on_return=True` is a trusted opt-in for disposable jobs: write usage, then exit without joining candidate non-daemon threads; the host waits for Bubblewrap/PID-namespace disposal before accepting the result. The default remains false. A trusted `run_isolated(..., parse=...)` callback may raise a `RuntimeError` subclass for a JSON-reported infrastructure failure while the temporary worker log still exists. That exception retains its type, details and partial result, with a private credential-redacted stdout/stderr tail bounded by `log_bytes` even after UTF-8 replacement/redaction. The existing ValueError/TypeError/KeyError candidate-validation behavior is unchanged. Successful returns do not retain logs; generic sandbox code does not interpret problem-specific JSON fields or printed text.

## Run directory

`manifest.json` (frozen settings and hashes), `status.json`, `checkpoint.json` and `checkpoints/`, `initialization/`, `epoch_N/proposal_NNN/` (context, generations, OpenEvolve logs), `evidence/` (problem-owned), `evaluation_attempts/` (private per-call envelopes), `api_usage/` and `api_cost_summary.json`, then `selection.json`, `selected_policy.py` only for a candidate selection and, after `--assess`, `outer_assessment.json`. Failed finalists add `final_selection/SOURCE_SHA/failure/` with private failure/traceback records and a bounded worker-log tail when the sandbox supplies one. League campaigns add `league/round_NNN.json` and `league/final.json` (frozen opponents with sources; each proposal's context records the file's hash) and `league/state.json` (champions and the rounds they were crowned). Checkpoints retain inactive program history as well as active island membership; restoration preserves both and rejects dangling references rather than reconstructing missing records.

## Private parser-failure logging verification (2026-11-06)

The generic parser regression covers an exit-0 JSON result rejected with a custom infrastructure exception, unchanged exception identity/details, bounded invalid-UTF8 logs, credential redaction and unchanged successful return values. BGLLM's real Bubblewrap smoke covers both pooled and disposable execution, retained nested causes, three unscored failed attempts and exclusion from feedback artifacts, using a fake native backend and no inference. The complete non-integration backend suite passes **714 tests plus 68 subtests**, with two existing warnings. `../bgllm/runs/diagnostics/fle-feedback-failures-20261106/` retains focused/full logs. Application-owned cause capture and classification stay outside `evolve_harness`; this does not recover historical logs or require logging every successful execution.

## Explicit execution-protocol continuations (2026-11-07)

Problems may declare opaque `execution_protocol(settings)` JSON independently of immutable scientific/task descriptions and environment provenance. Nonempty rules are recorded in the manifest, copied into proposal contexts, and checked by spawned evaluators and one-time assessment. A continuation compares this field even when its legacy parent lacks it; a difference requires `--accept-protocol-change` and is retained in `continuation.protocol_changes`. This does not authorize changed seeds, scoring/task descriptions, league components or environment pins. No domain timeout classification or policy-execution timer is implemented in this backend. The problem still owns confirmed candidate forfeits, disposal and infrastructure failures. Standard continuation restarts an uncommitted batch from its last committed population; all old calls/attempts remain accounted for and no completed child is silently injected.

The paused-campaign regression checks explicit execution-protocol approval and ancestor immutability. Full offline non-integration suite:714 tests plus68 subtests, two existing warnings. Integration verification and a real disposable-sandbox cumulative-deadline smoke belong to BGLLM at `runs/diagnostics/fle-cumulative-budget-20261107/`; no hosted/native execution was used in these tests.

## Configurable feedback budget verification (2026-11-06)

The generic limit remains 4,000 bytes; problem defaults and the frozen `--feedback-max-bytes` override allow larger feedback without adding a structured schema or exposing private evaluator details. Feedback text above 4 KB survives initialization/reuse, refresh, inline/file-backed migration, checkpoint reload and the actual worker prompt path. A paused offline campaign inherits 12,000 on resume and rejects an explicit change back to 4,000. `.venv/bin/python -m pytest tests --ignore=tests/integration -q -p no:cacheprovider` passes **713 tests plus 68 subtests**, with two existing suite warnings. The integrating BGLLM FLE problems select 12,000; their guarded dry runs and offline projections of 210 archived maps confirm the resolved limit reaches prompts. Evidence: `../bgllm/runs/diagnostics/fle-feedback-12k-20261106/`. No hosted model or simulator execution, score changes, historical rewrites, commit or push.

## Artifact-copy verification (2026-11-06)

The generic migration fix preserves already-stored artifacts without changing the text-only feedback contract, 4,000-byte limit, refresh policy, scoring or migration selection. The two empty-island copy paths use the same independent-storage helper. Offline regressions reproduce the prior loss/aliasing and verify opaque JSON/binary preservation, source refresh/deletion independence, directory-retention age, persisted references and identical original/migrant worker requests after checkpoint reload (inline and file-backed feedback). Private artifact keys remain excluded from harness prompts; missing historical feedback is not backfilled.

Verification: `.venv/bin/python -m pytest tests/harness -q -p no:cacheprovider` passes **158 tests**; `.venv/bin/python -m pytest tests --ignore=tests/harness --ignore=tests/integration -q -p no:cacheprovider` passes **552 tests plus 68 subtests**. Logs are in `runs/diagnostics/migration-artifacts-20261106/`. The first harness run had one unrelated false positive: the Codex test rejects the substring `999` anywhere in its mocked usage JSON, and `elapsed_s=0.00025737599935382605` contained it while cost remained null; the unchanged full harness rerun passes. That failure and usage fixture are retained. Initial regression fixture setup error is also retained separately from the corrected pre-fix failures. No paid/subscription inference, external simulator or historical run changes.

## Backend-only verification (2026-11-03)

The proposal-centric scheduler, independent league binding, per-invocation envelopes and parent-snapshot tracing passed `.venv/bin/python -m pytest tests --ignore=tests/integration -q -p no:cacheprovider`: **693 passed, 65 subtests**, two existing warnings (multi-threaded fork and a test returning a value). Focused contracts exercise independently timed validation/league updates, ordered parallel proposals, legacy round/IID compatibility, pause after a prepared league refresh without repeating it on resume, score/feedback preservation, immutable duplicate-identity records, credential redaction and missing-parent trace lookup. All model clients in campaign tests are offline stand-ins; no paid/subscription inference or external simulator was used.

`runs/diagnostics/backend-scheduling-20261103/` retains suite logs and fixed-objective/league dry-run previews. Initial checks caught two outdated assertions and a trace-capture flag missing from worker configuration serialization; the final hook carries that flag in the scheduling snapshot instead. The corrected full suite is `backend-offline.log`; earlier failed checks are retained separately. Generic invocation records preserve returned results, not a problem's complete external evidence. This backend-only change neither modifies nor establishes readiness of downstream adapters, persistent helper runtimes, simulators or task rewards. No commit or push was made.

## Syncing with upstream

```
git fetch upstream
git merge upstream/main
.venv/bin/python -m pytest tests -q --ignore=tests/integration
```

Merge rather than rebase, since others clone this repository. Conflicts can only touch the hook lines and the `pyproject.toml` package list.
