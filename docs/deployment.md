# Deployment

## Recommended starting point

- Frontend remains on `myhairscan.com`
- Backend is a separate FastAPI service
- Runtime deploy contains only model artifacts, config, and catalog data

## Keep out of deploy bundle

- raw dataset zips
- extracted images
- generated training caches
- notebooks

## Suggested paths

- local repo: `D:\ScalpScan\scalpscan-api`
- local raw data: `D:\유형별 두피 이미지`

## Serving notes

Start with a Vercel-compatible FastAPI service if the bundle remains small enough. Keep the API contract stable so the same service can move to Render or Modal later without frontend changes.
