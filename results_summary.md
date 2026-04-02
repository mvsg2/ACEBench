# ACEBench Results Summary

**Model**: gpt-4o-mini-2024-07-18  
**Category**: atom (normal_atom_*)  
**Language**: English  
**Date**: 2026-04-02  

## Scores

| Category                | Accuracy | Correct | Total |
|-------------------------|----------|---------|-------|
| normal_atom_bool        | 0.86     | 43      | 50    |
| normal_atom_enum        | 0.94     | 47      | 50    |
| normal_atom_number      | 0.98     | 49      | 50    |
| normal_atom_list        | 0.92     | 46      | 50    |
| normal_atom_object_deep | 0.68     | 34      | 50    |
| normal_atom_object_short| 0.90     | 45      | 50    |
| **Overall (atom avg)**  | **0.88** | **264** | **300** |

## Notes

- `normal_atom_object_deep` is the weakest category (0.68) — the model struggles with deeply nested object arguments.
- Most errors in `normal_atom_bool` are **addition_args** errors: the model adds extra boolean parameters not requested.
- Detailed per-item score files are in: `score_all/score_en/gpt-4o-mini-2024-07-18/`

## Setup Notes (Windows)

- vLLM import patched to be conditional in `model_inference/model_infer.py` (Linux-only, not needed for API models)
- Run inference with: `.venv/Scripts/python generate.py --model gpt-4o-mini-2024-07-18 --category atom --language en --num-threads 4`
- Run eval with: `PYTHONUTF8=1 .venv/Scripts/python eval_main.py --model gpt-4o-mini-2024-07-18 --category atom --language en`
