# MTB Trail Conditions Predictor

Predicts ride conditions for the Alum Creek mountain bike trails (Phase 1 and Phase 2, Ohio) for the next 7 days. The site shows a rideability score for each trail, day and time slot, and riders can vote on the real conditions to improve the model.

## How it works

```
Cloudflare Worker (cron) ──dispatch──> GitHub Actions ──commit──> docs/predictions.json ──> GitHub Pages site
        ^                                    │                                                   │
        └──────────── votes (KV) <───────────┴────────── rider votes (POST /vote) <──────────────┘
```

1. **Data sources**
   - Weather: [Open-Meteo](https://open-meteo.com/) forecast, historical-forecast and archive APIs.
   - Labels: trail condition reports from MTBProject (`src/scraper.py`), plus rider votes stored in Cloudflare KV. MTBProject shows only the age of a recent report ("17 hours ago"); `src/report_dates.py` changes the age to an Ohio date and finds copies that are already saved.
   - Creek level: USGS gauge 03228805 (Alum Creek), daily peak height. The gauge has data only up to yesterday. For days with no reading (forecast days, or a failed refresh), `predict.py` holds the last observed peak, and `signals.creek_carried_forward_days` in `predictions.json` gives the number of held days (-1 = no gauge data). `scripts/eval_creek_feature.py` tests the creek features (December 2026 result: removing them makes the Ensemble model much worse, so they stay).
   - Lake level: Alum Creek Lake daily mean and max elevation from the USACE Huntington District CWMS Data API (`src/lake_level.py`, cache `data/lake_level.json` from 2025-05-01). It is **not** a model feature and is not shown on the site. `scripts/eval_lake_feature.py` tests it as a feature candidate (December 2026 result: worse for NBM and Ensemble, so not added).
2. **Features** (`src/features.py`): rain, snow and precipitation totals over 1 to 7 days, soil moisture and temperature, air temperature, dry-day counts, forecast precipitation, the last MTBProject report, creek peaks, and intraday values (hour, rain since midnight, hours since rain).
3. **Models** (`src/train.py`): two scikit-learn `GradientBoostingClassifier` models with the same features but different weather sources:

   | Model | Weather source | File |
   |---|---|---|
   | NBM | NOAA National Blend of Models (`ncep_nbm_conus`) | `model/model_intraday_nbm.joblib` |
   | Ensemble | Average of NBM, Météo-France and JMA | `model/model_intraday_ensemble.joblib` |

   Each model uses its own weather data for training and for forecasts. Soil data (moisture and temperature) comes from ECMWF IFS 0.25° (`ecmwf_ifs025`) for both models; no other IFS data is used. The IFS model was removed in December 2026 because its weather data was the least accurate of the three sources. See `CLAUDE.md` for the full rule.

   A third model, the **Soil model** (`src/soil_model.py`, trained by `src/train_soil.py`, file `model/model_soil.joblib`), is a small logistic regression on 8 inputs: IFS soil moisture (0-1 cm and 0-9 cm) and soil temperature (0 and 6 cm) **at the slot hour**, plus NBM air temperature at the slot, frozen hours in the 12 h before the slot, hours above 0 °C since the last freeze, and the 12 h minimum air temperature. The main models use soil from 00:00 of the day before. The hourly IFS soil for training is cached in `data/soil_hourly_ifs.json`. The Soil model gives the primary score on the site. If an input is missing, its score is null and `signals.soil_model_missing` is true; that day then uses the NBM score (or Ensemble if NBM has none).
4. **Predictions** (`src/predict.py`): fetches the forecasts, builds features, scores each trail, day and slot with the NBM, Ensemble and Soil models, and writes `docs/predictions.json`. The Soil model is the primary score, and `signals.primary_model` names the model that gave each day's `score` (`"soil"`, or `"nbm"`/`"ensemble"` as fallback). Ensemble is the primary weather source for the day signals and features; if the Ensemble model cannot run, NBM is used and `signals.weather_model` is `"nbm"`.
5. **Site** (`docs/`): GitHub Pages serves `docs/index.html`, which reads `predictions.json` and sends votes to the worker. `docs/feature_importances.html` shows feature importance for the NBM and Ensemble models, and the feature weights of the Soil model (`train.py` and `train_soil.py` both rewrite it). A ⚠️ icon on a slot or day opens a popup that compares the NBM, Ensemble and Soil scores and their inputs; it shows when any two scores differ by 25 points or more.

## Automation

The Cloudflare Worker (`cloudflare/worker.js`, name `mtcp-votes`) starts the prediction and retrain runs. The only GitHub Actions schedule is the weekly model validation.

| Worker cron (UTC) | Action |
|---|---|
| `5 5 * * *` and `55 8,12,16,20 * * *` | Dispatch `daily-predict.yml` (5 runs a day) |
| `0 13 * * 1` (Sunday: Cloudflare counts 1 = Sunday) | Dispatch `retrain.yml`, only if there are new votes since the last retrain |

Workflows in `.github/workflows/`:

- `daily-predict.yml`: runs `predict.py` and commits the updated predictions and caches.
- `retrain.yml`: scrapes reports, downloads votes, extends the weather caches, retrains the NBM, Ensemble and Soil models, predicts, and commits the results.
- `marginal-day-alert.yml`: after each prediction run, opens a GitHub issue when today's score for a trail is 40% to 74%.
- `model-validation.yml`: every Sunday at 15:00 UTC, runs `scripts/validate_models.py`. It scores last week's published Soil, NBM and Ensemble predictions against the owner's votes (the ground truth; MTBProject reports are a secondary table) and gives accuracy, Brier score, AUC and bias and checks the weather caches and published features (missing dates, null soil fields, default soil temperatures). When a limit is breached, it opens an issue with the label `model-validation`. You can also start it by hand from the Actions tab.
- `pr-checks.yml`: on each pull request, checks that the models match their feature lists, trains small sample models and the Soil model, runs `predict.py`, and validates `predictions.json`.
- `claude-review.yml`: on each pull request, Claude reviews the change against the PR review checklist in `CLAUDE.md` and posts comments. Needs the `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` secret; without one it skips.
- `deploy-worker.yml`: deploys `cloudflare/worker.js` with wrangler when a push to `main` changes `cloudflare/`, or by hand from the Actions tab. Needs the `CLOUDFLARE_API_TOKEN` secret (optional `CLOUDFLARE_ACCOUNT_ID`).
- `claude.yml`: write `@claude` in a PR or issue comment to ask Claude a question or for a change. Same secrets.

Worker endpoints: `POST /vote`, `DELETE /vote?trail=&date=&slot=` (clears one vote; the site calls it when you tap a selected dot again), `GET /votes` (`?all=1` for all votes), `POST /retrained`, `GET /status`, `GET /debug`.

## Run locally

```bash
pip install -r requirements.txt
python src/fetch_alt_weather.py          # extend the NBM and Ensemble weather caches
python src/train.py --source nbm
python src/train.py --source ensemble    # also the default source
python src/train_soil.py                 # Soil model (fetches missing hourly IFS soil)
VOTES_WORKER_URL=https://mtcp-votes.mr-tony-82.workers.dev python src/predict.py
```

If you change `src/features.py` or `src/train.py`, retrain both models and commit the model files with the code. `CLAUDE.md` lists the files.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Scraper, weather client, features, training and prediction |
| `model/` | Trained model files |
| `data/` | Weather caches, feature snapshots, scraped reports, votes, creek gauge, lake level |
| `docs/` | GitHub Pages site and `predictions.json` |
| `cloudflare/` | Vote and scheduler worker (`wrangler.toml`, `worker.js`) |
| `config/trusted_users.txt` | MTBProject users whose reports get extra trust |
| `scripts/model_comparison.py` | Compares the NWP weather models against votes |
| `scripts/eval_lake_feature.py` | Tests lake level as a model feature (offline, writes nothing) |
| `tests/` | Unit tests; run each file with `python` (PR Checks runs them) |
| `scripts/validate_models.py` | Weekly accuracy and data health report (no dependencies) |
