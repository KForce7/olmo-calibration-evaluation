import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd 
import os
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--split", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--start", type=int, default=0)
args = parser.parse_args()

device = "mps"
model_name = args.model
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
model.eval()

letters = ["A", "B", "C", "D"]
letter_ids = []
for letter in letters:
    ids = tok.encode(" " + letter, add_special_tokens=False)
    assert len(ids) == 1
    letter_ids.append(ids[0])

ds = load_dataset("cais/mmlu", "all", split=args.split)
if args.limit:
    ds = ds.select(range(args.limit))
ds_dev = load_dataset("cais/mmlu", "all", split="dev")
ds = ds.select(range(args.start, len(ds)))

shots = {}
for row_dev in ds_dev:
    subject = row_dev["subject"]
    if subject not in shots:
        shots[subject] = []
    shots[subject].append(row_dev)

def get_choice_probs(prompt, letter_ids):


    inputs = tok(prompt, return_tensors="pt").to(device)
    n_tokens = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=1)

    next_token_scores = out.logits[0, -1]
    letter_scores = next_token_scores[letter_ids].float()
    probs = torch.softmax(letter_scores, dim=-1)
    all_probs = torch.softmax(next_token_scores.float(), dim=-1)
    letter_mass = all_probs[letter_ids].sum().item()
    return probs.tolist(), letter_mass, n_tokens

def format_prompt(row, include_answer=False):
    text = row["question"] + "\n"
    for letter, choice in zip(letters, row["choices"]):
        text += f"{letter}. {choice}\n"
    text += "Answer:"
    if include_answer:
        text+= (" " + letters[row["answer"]] + "\n\n") 
    return text

def build_5shot_prompt(row, shots):
    subject_name = row["subject"].replace("_", " ")
    text = "The following are multiple choice questions (with answers) about " + subject_name + ".\n\n"
    for shot in shots[row["subject"]]:
        text += format_prompt(shot, include_answer=True)
    text += format_prompt(row)
    return text

os.makedirs(os.path.dirname(args.out), exist_ok=True)
results = []
for i, row in enumerate(tqdm(ds)):
    probs, mass, n_tokens = get_choice_probs(build_5shot_prompt(row, shots), letter_ids)
    pred = probs.index(max(probs))
    answer = ["A", "B", "C", "D"][int(row["answer"])]
    results.append({
        "idx": args.start + i,
        "subject": row["subject"],
        "answer": answer,
        "p_A": probs[0],
        "p_B": probs[1],
        "p_C": probs[2],
        "p_D": probs[3],
        "pred": pred,
        "confidence": max(probs),
        "is_correct": int(row["answer"]) == pred,
        "letter_mass": mass,
        "prompt_tokens": n_tokens
        })
    if (i + 1) % 500 == 0:
        pd.DataFrame(results).to_csv(args.out, index=False)
    if (i + 1) % 100 == 0:
        torch.mps.empty_cache()
pd.DataFrame(results).to_csv(args.out, index=False)
print(f"done: {len(results)} rows saved to {args.out}")