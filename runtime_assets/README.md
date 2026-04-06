This folder is the deployable runtime bundle for ScalpScan.

It is intentionally small and safe to keep in Git:

- model artifact files used by inference
- product catalog snapshot used by recommendations

It must not contain the raw Korean dataset `유형별 두피 이미지` = `scalp images by category/type`.

Refresh the contents after retraining with:

```powershell
python .\scripts\prepare_runtime_assets.py
```
