"""Test the fine-tuned media NL->SQL model on your own sentences.

Points the script at the merged 16-bit model (recommended) or the adapter + base.
The prompt/chat template matches training exactly (system + schema + Today + question).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from media_sql_dataset import make_schema  # canonical schema (keeps prompt in sync)

SCHEMA = make_schema(0)["schema_sql"]
SYSTEM = ("You are a SQL assistant. Given the table schema, return only one "
          "executable SQL query. No explanation, no markdown fences.")


def build_prompt(tokenizer, question, today):
    context = SCHEMA + "\nToday: " + today
    user = f"### Schema:\n{context}\n\n### Question:\n{question}"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def load_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto")
    model.eval()
    return tokenizer, model


def ask(tokenizer, model, question, today="2027-01-01", max_new_tokens=160):
    import torch

    prompt = build_prompt(tokenizer, question, today)
    ids = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", "media_slang_chat_merged_16bit"),
                    help="Merged 16-bit model dir, or adapter dir (use adapter only with --base).")
    ap.add_argument("--base", default="unsloth/Qwen2.5-Coder-1.5B-Instruct",
                    help="Base model used when --model is a LoRA adapter.")
    ap.add_argument("--questions", default=str(Path(__file__).parent / "questions.txt"))
    ap.add_argument("--today", default="2027-01-01")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args()

    tokenizer, model = load_model(args.model)

    path = Path(args.questions)
    questions = [
        l.strip() for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.lstrip().startswith("#")
    ]
    print(f"Model: {args.model}\nQuestions: {len(questions)}\n")
    for q in questions:
        print(f"Q: {q}")
        try:
            print(f"A: {ask(tokenizer, model, q, args.today, args.max_new_tokens)}\n")
        except Exception as e:
            print(f"ERROR: {e}\n")


if __name__ == "__main__":
    main()
