# Deployment

## Recommended starting point

- Frontend remains on `myhairscan.com`
- Backend is a separate FastAPI service on Render
- GitHub pushes to `main` trigger automatic redeploys
- Runtime deploy contains only model artifacts, config, and product catalog data

## Production runtime bundle

The deployment uses checked-in runtime assets instead of the raw Korean dataset `유형별 두피 이미지` = `scalp images by category/type`.

- `runtime_assets/model/`
- `runtime_assets/catalog/notino_products.json`

Refresh them locally with:

```powershell
python .\scripts\prepare_runtime_assets.py
```

## Keep out of deploy bundle

- raw dataset zips
- extracted images
- generated training caches
- notebooks
- local manifests in `artifacts/manifest/`

## Render setup

1. Connect the GitHub repo `dbxdrgsl/scalpscan-api` to Render.
2. Create a Web Service from the repo root.
3. Let Render read `render.yaml` from the repository for build and start commands.
4. Set the custom domain to `api.myhairscan.com`.
5. Point the frontend to that API base URL.

## Runtime environment

- `SCALPSCAN_MODEL_DIR=/opt/render/project/src/runtime_assets/model`
- `SCALPSCAN_CATALOG_PATH=/opt/render/project/src/runtime_assets/catalog/notino_products.json`
- `SCALPSCAN_ALLOWED_ORIGINS=https://myhairscan.com,https://www.myhairscan.com`
- `SCALPSCAN_LOW_CONFIDENCE_THRESHOLD=0.55`
- `SCALPSCAN_TOP_K_PRODUCTS=5`

`SCALPSCAN_DATA_ROOT` is not required in production inference.

## Local development

- local repo: `D:\ScalpScan\scalpscan-api`
- local raw data: `D:\유형별 두피 이미지`
- local default model path falls back to `artifacts\models\latest` when `runtime_assets/model/` is missing

## Serving notes

Render is the default deployment target for GitHub auto-deploys. Keep the API contract stable so the same service can move later to Vercel or Modal without frontend changes.
