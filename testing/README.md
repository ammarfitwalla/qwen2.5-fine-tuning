# Testing the fine-tuned model

`test_model.py` loads the merged model and runs your own questions through the exact
training prompt (system + schema + `Today:` + question).

## 1. Put the model in place
Use the merged model folder `media_slang_chat_merged_16bit` (recommended).
Copy it here (e.g. `testing/media_slang_chat_merged_16bit/`) or point to it with `--model`.

## 2. Install
```bash
pip install -r requirements.txt
```

There is also `test_model.ipynb` — a Colab notebook that mounts Drive and loads the model
from Drive. Set `DRIVE_FOLDER`, `MODEL_PATH`, and `QUESTIONS_PATH` in its second cell,
then run the cells.

## 3. Run
```bash
python test_model.py --model media_slang_chat_merged_16bit --today 2027-01-01
```
Edit `questions.txt` to add your sentences (one per line; `#` comments are ignored).

Useful options:
- `--today YYYY-MM-DD` — reference date for "last year"/"last <month>" (default 2027-01-01)
- `--max-new-tokens N` — generation cap (default 160)
- `--model PATH` — path to the merged model (or env `MODEL_PATH`)

Note: `media_slang_chat_adapter` is a LoRA adapter and needs the base model.
If you only have the adapter, load base + adapter with Unsloth instead, or merge first
(`model.save_pretrained_merged(...)`) and point `--model` at the merged folder.
