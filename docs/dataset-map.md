# Dataset Map

The raw dataset stays external to the repository and is treated as source-of-truth.

## Raw folders

- `Meta` = metadata
- `Training` = training split
- `Validation` = validation split
- `원천` = source / raw image
- `라벨` = label

## Severity translations

- `양호` = healthy / normal
- `경증` = mild
- `중등도` = moderate
- `중증` = severe

## Condition translations

- `미세각질` = fine keratin / micro-flaking
- `피지과다` = excess sebum / oily scalp
- `모낭사이홍반` = interfollicular erythema / redness
- `모낭홍반농포` = follicular erythema/pustules
- `비듬` = dandruff
- `탈모` = hair loss / alopecia

## View codes

- `TH` = top view
- `LH` = left view
- `RH` = right view
- `BH` = back view

## Notes

- The same image can appear in multiple condition archives.
- The canonical manifest collapses duplicate archive memberships into one row per image.
- Metadata is joined by image stem using the `Meta` zip.
