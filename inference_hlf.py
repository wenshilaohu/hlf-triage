
import os, json, warnings, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from sklearn.metrics import (
    classification_report, precision_recall_fscore_support,
    accuracy_score, confusion_matrix
)
from tqdm import tqdm

warnings.filterwarnings("ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = "./hlf_macbert_output"
HAODF_PATH = "data/haodf.csv"
BATCH_SIZE = 16
MAX_LEN = 128

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


with open(os.path.join(MODEL_DIR, "label_mapping.json"), "r", encoding="utf-8") as f:
    label_map = json.load(f)
label_map = {int(k): v for k, v in label_map.items()}
num_labels = len(label_map)
print(f"\nLabel mapping ({num_labels} classes):")
for i, n in label_map.items():
    print(f"  {i}: {n}")


config = AutoConfig.from_pretrained(MODEL_DIR, num_labels=num_labels)
model = AutoModelForSequenceClassification.from_config(config)
state_dict = torch.load(os.path.join(MODEL_DIR, "pytorch_model.bin"), map_location="cpu")
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
print("\nModel loaded.")


df = pd.read_csv(HAODF_PATH, encoding="utf-8")
print(f"\nHaodf: {len(df)} rows, columns: {df.columns.tolist()}")

print(f"Label distribution:")
print(df["Label"].value_counts())


name_to_id = {v: k for k, v in label_map.items()}


unmapped = df[~df["Label"].isin(name_to_id)]
if len(unmapped) > 0:
    print(f"Warning: {len(unmapped)} rows with unmapped labels: {unmapped['Label'].unique()}")
    df = df[df["Label"].isin(name_to_id)]

df = df.reset_index(drop=True)
df["label_id"] = df["Label"].map(name_to_id)

print(f"Valid rows: {len(df)}")


class InferDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tok(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

texts   = df["detail"].tolist()
labels  = df["label_id"].tolist()

ds = InferDataset(texts, labels, tokenizer, MAX_LEN)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)


all_preds, all_labels = [], []

with torch.no_grad():
    for batch in tqdm(dl, desc="Inference"):
        ids = batch["input_ids"].to(DEVICE)
        am  = batch["attention_mask"].to(DEVICE)
        lb  = batch["labels"].to(DEVICE)

        logits = model(input_ids=ids, attention_mask=am).logits
        preds  = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(lb.cpu().numpy())


acc = accuracy_score(all_labels, all_preds)
_, _, f1_macro, _ = precision_recall_fscore_support(all_labels, all_preds, average="macro", zero_division=0)
_, _, f1_weighted, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)

print(f"\n{'='*50}")
print(f"HLF on Haodf (N={len(df)})")
print(f"{'='*50}")
print(f"Accuracy:      {acc:.4f}")
print(f"Macro F1:      {f1_macro:.4f}")
print(f"Weighted F1:   {f1_weighted:.4f}")

valid_labels = sorted(set(all_labels))
print(f"\nPer-Class:")
print(classification_report(
    all_labels, all_preds,
    target_names=[label_map[i] for i in valid_labels],
    digits=4, zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_preds))

# 逐类
print(f"\n{'Category':<35} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
print("-" * 75)
for i in valid_labels:
    p, r, f, s = precision_recall_fscore_support(
        all_labels, all_preds, labels=[i], average=None, zero_division=0
    )
    print(f"{label_map[i]:<35} {p[0]:>10.4f} {r[0]:>10.4f} {f[0]:>10.4f} {s[0]:>10}")

result = {
    "dataset": "Haodf",
    "n_samples": len(df),
    "accuracy": acc,
    "macro_f1": f1_macro,
    "weighted_f1": f1_weighted
}
json.dump(result, open("./haodf_hlf_result.json", "w"), indent=2, ensure_ascii=False)
print(f"\nSaved to haodf_hlf_result.json")
