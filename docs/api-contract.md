# API Contract

The ScalpScan backend is designed for `myhairscan.com` as a JSON-only service.

## Endpoints

- `GET /v1/health`
- `GET /v1/model-info`
- `POST /v1/analyze`
- `POST /v1/recommend`
- `POST /v1/analyze-and-recommend`

## `POST /v1/analyze`

Multipart form:

- `image`: optional single uploaded scalp image for backwards compatibility
- `images`: one or more uploaded scalp images for multi-view analysis
- `questionnaire_json`: optional JSON string
- `capture_view`: optional single view code like `TH`, `LH`, `RH`, `BH`
- `capture_views_json`: optional JSON array of view codes aligned to `images`

Response shape:

- overall `profile`: fused six severity scores `0..3`
- overall `confidence`: fused per-target confidence `0..1`
- `analytics`: derived summary fields for the fused result
- `per_view`: per-image predictions, confidence, warnings, and capture-view metadata
- `warnings`: triage or low-confidence warnings
- `summary`: short user-facing explanation

## `POST /v1/recommend`

JSON body:

- `profile`: six severity scores
- `questionnaire`: optional personalization inputs
- `top_k`: optional ranking count
- `max_price`: optional price cap

Response shape:

- `recommendations`: ranked products with reasons
- `routine_guidance`: product-safe and routine-safe guidance
- `warnings`: escalation or policy warnings

## `POST /v1/analyze-and-recommend`

Same upload contract as `analyze`, but returns both fused analysis and product recommendations in one payload.
