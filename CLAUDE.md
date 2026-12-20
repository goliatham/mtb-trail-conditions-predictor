# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:6cd5cc61 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Status in this repo:** beads data is local only. `.beads/` is in `.gitignore` and the git remote has no `refs/dolt/data` ref, so issues do not sync between machines. If `bd` is not installed (for example, in a cloud session), skip the beads steps and report work in your handoff summary instead.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->


## Build & Test

```bash
pip install -r requirements.txt

# Optional: refresh condition reports and the NBM/ensemble weather caches
python src/scraper.py
python src/fetch_alt_weather.py

# Train the two models (Ensemble is the default source)
python src/train.py --source nbm
python src/train.py --source ensemble

# Soil model (primary score on the site)
python src/train_soil.py

# Predict
VOTES_WORKER_URL=https://mtcp-votes.mr-tony-82.workers.dev python src/predict.py

# Unit tests (no pytest needed; PR Checks runs them too)
for t in tests/test_*.py; do python "$t"; done
```

Each test file in `tests/` runs on its own with `python`.

## Conventions & Patterns

### Feature/model changes require a committed retrain

Any change to `src/features.py` or `src/train.py` is **not complete** until:
1. `python src/train.py` runs successfully for both sources (`nbm`, `ensemble`)
2. `python src/predict.py` runs successfully
3. All generated files are committed alongside the code change:
   - `model/model_intraday_nbm.joblib`
   - `model/model_intraday_ensemble.joblib`
   - `data/feature_snapshots.json`
   - `data/weather_cache_nbm.json`, `data/weather_cache_ensemble.json`
   - `data/last_forecast.json`, `data/creek_gauge.json`
   - `docs/predictions.json`, `docs/feature_importances.html`

The model files must be trained on the same feature set `predict.py` uses — shipping code without updated models breaks the GitHub Actions predict workflow.

### Per-model data consistency

There are two weather ML models: NBM and Ensemble. The Soil model (below) gives the primary score. The IFS model (`ecmwf_ifs025` weather) was removed in December 2026 because its weather data was the least accurate. Each model must use its **own** data source end-to-end — both for historical features and forecast features. Do not share or average weather/precipitation data across models unless explicitly instructed. Do not use `ecmwf_ifs025` rain or temperature for any model, and do not fill a missing day from another model.

| Feature | NBM model | Ensemble model |
|---|---|---|
| Historical weather | `weather_cache_nbm.json` for training; live `ncep_nbm_conus` history in `predict.py` | `weather_cache_ensemble.json`; `predict.py` fetches days after the cache end live from the same 3 models |
| Forecast precipitation | NBM forecast (`ncep_nbm_conus`) | Average of 3 NWP models (`ncep_nbm_conus`, `meteofrance_seamless`, `jma_seamless`; see `ENSEMBLE_MODELS` in `src/fetch_alt_weather.py`, which `predict.py` imports) |
| `precip_2d`, `rain_3d_to_7d_mm`, `hours_since_rain` | From NBM data | From ensemble data |

Ensemble is the primary **weather** model: its data drives the day signals, `features` and the feature snapshots. If the Ensemble model cannot run (no forecast, or a history day is missing), `predict.py` uses NBM instead and sets `signals.weather_model` to `"nbm"` in `predictions.json`.

**Soil model** (`src/soil_model.py`, `model/model_soil.joblib`): the primary score on the site (`score` on each day and slot). NBM and Ensemble show next to it in the site popup. If the Soil model has no score for any slot of a day, that day uses NBM (then Ensemble), and `signals.primary_model` names the model used (`"soil"`, `"nbm"` or `"ensemble"`; order in `SCORE_ORDER` in `predict.py`). It uses `ecmwf_ifs025` soil at the slot hour (`data/soil_hourly_ifs.json` for training, a live hourly fetch in `predict.py`) and NBM air temperature only. If you change `src/soil_model.py` or `src/train_soil.py`, run `python src/train_soil.py` and commit `model/model_soil.joblib` and `data/soil_hourly_ifs.json`; `scripts/ci/check_model_features.py` checks the model against `SOIL_FEATURE_COLUMNS`.

**Intentional exceptions — these ARE shared across both models:**

- **Soil features** (`soil_moisture`, `soil_moisture_deep`, `soil_temp_*`): sourced from `ecmwf_ifs025` only, because other NWP models don't reliably provide soil data. `fetch_alt_weather.IfsSoil` writes them into both caches, and `predict.py` fetches the `ecmwf_ifs025` forecast and history for soil only (`_overlay_soil()`).
- **`prior_report_score`**: derived from MTBProject trail condition report, fetched once per trail and shared across both models.
- **Training labels / user vote scores**: from Cloudflare KV (user feedback), shared across all models — these are ground truth, not model-specific inputs.

If you find yourself writing `precip_2d_canon` or averaging weather cache values across models, stop and re-read this rule.

## PR review checklist

The Claude PR Review workflow (`.github/workflows/claude-review.yml`) uses this list. Human reviewers can use it too. For each item, report OK, PROBLEM, or N/A.

1. **Base branch is `main`.** Do not stack PRs. A PR whose base is another feature branch merges into that branch, not into `main`. Flag any base other than `main`.
2. **PR Checks pass.** The `PR Checks` workflow (`.github/workflows/pr-checks.yml`) must pass on the latest commit. Note: pushes made by the GitHub Actions bot (for example, the Retrain Model workflow committing to a PR branch) do not start PR Checks. If the latest commit is from `github-actions[bot]`, say that the checks did not run on it.
3. **Feature or model change has a committed retrain.** If the PR changes `src/features.py` or `src/train.py`, the PR must also commit all files listed under "Feature/model changes require a committed retrain" above (two model files, feature snapshots, caches, predictions). Missing model files break the daily predict workflow. A retrain committed by the Retrain Model workflow on the PR branch is acceptable.
4. **Per-model data consistency.** NBM and Ensemble each use their own weather data for history and forecast. Only the listed exceptions (soil features, `prior_report_score`, labels) are shared. Flag any averaging or sharing of weather or precipitation data across models, and any use of `ecmwf_ifs025` data other than soil.
5. **Missing inputs use pessimistic defaults and are flagged.** When a weather, soil, creek, or report input is missing, the code must use a default that lowers the rideability score (wetter, colder, or more recent rain), not one that raises it. The code must also log a warning and record the fallback in `predictions.json` (for example, a field in `signals`). A silent default or an optimistic default (for example, 0 mm rain, or a warm soil temperature) is a PROBLEM.
6. **`predictions.json` shape.** If the PR changes the structure of `docs/predictions.json`, it must also update `docs/index.html` and `scripts/ci/validate_predictions.py`.
7. **Workflows and scheduling.** GitHub Actions has no schedules in this repo. The Cloudflare Worker (`cloudflare/worker.js`) dispatches all scheduled runs. A new scheduled workflow needs a matching worker cron or a clear reason. Workflows that commit must not break `daily-predict.yml` or `retrain.yml`.
8. **No secrets.** No API keys, tokens, or private URLs in code, config, or logs.
9. **Docs.** If behavior, workflows, or files change, `README.md` and this file must stay correct.
