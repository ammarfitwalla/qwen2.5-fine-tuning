# Media NL->SQL Fine-Tuning

Fine-tunes **Qwen2.5-Coder-1.5B** with Unsloth + LoRA on a synthetic, deterministic
media analytics NL->SQL dataset (spends, impressions, reach by product/state/month/year).

## Main notebooks
1. **`fine_tune_qwen2_5_media_sql.ipynb`** — trains on the **custom media dataset**
   (chat template, assistant-only loss). Chat-completions / LangGraph serving contract included.
   Needs `media_sql_dataset.py` + `media_sql_data/` (see "Dataset setup").
2. **`fine_tune_qwen2_5_sql.ipynb`** — standalone; trains on the **public**
   `b-mc2/sql-create-context` dataset (SFTTrainer, 4-bit, eval on held-out schemas).

## Supporting files
- `media_sql_dataset.py` — deterministic dataset generator (corrected version).
- `make_train.py` — appends extra pattern coverage to the training split (`train_v2.jsonl`).
- `media_sql_data/` — generated JSONL splits (`train.jsonl`, `train_v2.jsonl`, `val.jsonl`,
  `test_slang.jsonl`, `test_templates.jsonl`, `test_phrasing.jsonl`,
  `test_unseen_date.jsonl`, `handwritten_test.jsonl`, `intents.jsonl`).

## Dataset setup (custom media dataset)
Place `media_sql_dataset.py` and `media_sql_data/` where the notebook expects them
(e.g. `/content/drive/MyDrive/qwen-sql-instruct/` on Colab). The chat notebook imports
`media_sql_dataset as gen` and uses `gen.make_schema`, `gen.build_eval_db`, `gen.exec_match`, etc.

## Regenerate data
```bash
python media_sql_dataset.py       # writes media_sql_data/*.jsonl
python make_train.py media_sql_data  # appends missing patterns -> train_v2.jsonl
```
Defaults: 6000 train / 800 val / 600 per test split / 300 unseen-date / 120 handwritten rows.

## Dataset design
- Grain: one row per (product/brand, state, month, year) with measures.
- `spends`/`impressions` additive (SUM); `reach` non-additive (MAX for ranking only).
- Varied schema identifiers, held-out schemas/slang/templates, unseen date.
- Every SQL validated by executing gold vs prediction in SQLite (`exec_match`).

## Train
Both notebooks pin dependency versions, mount Drive for checkpoints, and compare base vs
fine-tuned execution accuracy on a held-out sample.

## Notes
- `backup/` and model outputs (`sql-model/`, `checkpoint-*`) are gitignored.
- Dataset JSONL is ~12MB and is committed so the project runs without regeneration.
- License: see Unsloth and Qwen model licenses.
