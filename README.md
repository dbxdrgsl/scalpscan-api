# ScalpScan API

ScalpScan API is the backend-first repository for the ScalpScan startup. It owns:

- raw dataset ingestion from an external Korean scalp dataset
- canonical manifest generation with English target names
- a six-head ordinal PyTorch model for scalp-condition severity scoring
- a FastAPI service for analysis and recommendation
- a product catalog loader and rules-first recommendation engine

The raw dataset stays outside Git and is referenced through environment variables when needed.

## Canonical targets

Each image is normalized into six ordinal targets with values `0..3`:

- `micro_flaking` from `미세각질` = fine keratin / micro-flaking
- `excess_sebum` from `피지과다` = excess sebum / oily scalp
- `interfollicular_erythema` from `모낭사이홍반` = interfollicular erythema / redness
- `follicular_pustules` from `모낭홍반농포` = follicular pustules / inflamed follicular lesions
- `dandruff` from `비듬` = dandruff
- `hair_loss` from `탈모` = hair loss / alopecia

Severity mapping:

- `0` = `양호` = healthy / normal
- `1` = `경증` = mild
- `2` = `중등도` = moderate
- `3` = `중증` = severe

## Repository layout

```text
scalpscan-api/
  apps/api/          # FastAPI service
  ml/                # data, training, evaluation, inference
  catalog/           # product catalog parsing and ranking
  configs/           # default runtime and training config
  docs/              # API and policy docs
  scripts/           # CLI entrypoints
  runtime_assets/    # tracked deploy-time model + catalog bundle
  artifacts/         # local artifacts, kept out of Git
```

## Quickstart

1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

2. Copy `.env.example` to `.env` and adjust paths if needed.

3. Build the canonical manifest:

```powershell
python .\scripts\build_manifest.py
```

4. Train a first model artifact:

```powershell
python .\scripts\train_model.py --manifest .\artifacts\manifest\manifest.csv --artifact-dir .\artifacts\models\scalp6_v1
```

5. Refresh the tracked runtime bundle used for deploys:

```powershell
python .\scripts\prepare_runtime_assets.py
```

6. Start the API:

```powershell
python -m uvicorn apps.api.app.main:app --reload
```

## Runtime assets

Production deploys do not need the raw Korean dataset `유형별 두피 이미지` = `scalp images by category/type`.

The checked-in runtime bundle lives in `runtime_assets/` and contains:

- `runtime_assets/model/` for the exported model artifact
- `runtime_assets/catalog/notino_products.json` for the product catalog used by the recommender

Refresh those files after retraining with:

```powershell
python .\scripts\prepare_runtime_assets.py
```

## GitHub auto-deploy

This repo is prepared for Render-based GitHub auto-deploys.

- Push to `main`
- Render rebuilds the FastAPI backend automatically
- Point `api.myhairscan.com` to the Render service
- Keep `myhairscan.com` as the frontend that calls this API over HTTPS

See [docs/deployment.md](docs/deployment.md) for the exact setup.

## Runtime environment

The default local assumptions are:

- `SCALPSCAN_DATA_ROOT=D:\유형별 두피 이미지`
- `SCALPSCAN_CATALOG_PATH=runtime_assets\catalog\notino_products.json`
- `SCALPSCAN_MODEL_DIR=runtime_assets\model`
- `SCALPSCAN_ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,https://myhairscan.com,https://www.myhairscan.com`

## Notes

- The shipped raw train/validation split is not trusted as the final evaluation split because the same image appears in both.
- Recommendation output is limited to product and routine guidance plus escalation messaging.
- The service is designed for integration with `myhairscan.com` over HTTPS and returns JSON only.
