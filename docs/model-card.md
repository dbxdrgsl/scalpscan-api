# Model Card

## Purpose

Estimate six scalp-condition severities from a single scalp image:

- micro flaking
- excess sebum
- interfollicular erythema
- follicular pustules
- dandruff
- hair loss

## Output

Each target is ordinal with values `0..3`.

## Non-goals

This model does not directly predict:

- continuous erythema index
- sebum/gloss index
- scale coverage percentage
- flake size in square millimeters
- hair density per square centimeter
- shaft diameter in micrometers
- follicular ostia measurements
- Norwood/Ludwig pattern
- itch score

## Intended use

- scalp analytics
- progress tracking
- product recommendation input
- triage prompting

## Not intended use

- diagnosis
- prescription recommendations
- clinical decision-making without dermatologist review
