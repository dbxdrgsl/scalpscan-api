# ScalpScan API

ScalpScan API is the backend-first repository for the ScalpScan startup. It owns:

- raw dataset ingestion from an external Korean scalp dataset
- canonical manifest generation with English target names
- a six-head ordinal PyTorch model for scalp-condition severity scoring
- a FastAPI service for analysis and recommendation
- a product catalog loader and rules-first recommendation engine

The raw dataset stays outside Git and is referenced through environment variables.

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
  artifacts/         # runtime artifacts, kept out of Git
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

5. Start the API:

```powershell
uvicorn apps.api.app.main:app --reload
```

## Runtime environment

The default local assumptions are:

- `SCALPSCAN_DATA_ROOT=D:\유형별 두피 이미지`
- `SCALPSCAN_CATALOG_PATH=D:\유형별 두피 이미지\notino-hair-llm-100-2026-03-25T10-13-29-359Z.json`
- `SCALPSCAN_MODEL_DIR=artifacts\models\latest`

## Notes

- The shipped raw train/validation split is not trusted as the final evaluation split because the same image appears in both.
- Recommendation output is limited to product and routine guidance plus escalation messaging.
- The service is designed for integration with `myhairscan.com` over HTTPS and returns JSON only.
