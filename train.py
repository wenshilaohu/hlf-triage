

import os, json, random, warnings, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, AutoConfig,
    AdamW, get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, precision_recall_fscore_support,
    accuracy_score, confusion_matrix
)
from tqdm import tqdm
from modelscope.hub.snapshot_download import snapshot_download

warnings.filterwarnings("ignore")


SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "./hlf_macbert_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 16
LR = 3e-5
EPOCHS = 10
PATIENCE = 3
MAX_LEN = 128

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("\nDownloading MacBERT from ModelScope...")
model_dir = snapshot_download("hfl/chinese-macbert-base")
print(f"Cached: {model_dir}")


DATA_PATH = "data/final_paper_dataset.csv"   

try:
    df = pd.read_csv(DATA_PATH, sep="\t", encoding="utf-8")
    if df.shape[1] == 1:
        raise ValueError("Only 1 column with tab")
except:
    df = pd.read_csv(DATA_PATH, sep=",", encoding="utf-8")

print(f"\nLoaded {len(df)} rows, {df.shape[1]} columns: {df.columns.tolist()}")

df = df.drop_duplicates(subset=["Text"]).reset_index(drop=True)
print(f"After dedup: {len(df)} rows")

# ==================== 3. 标签编码 ====================
le = LabelEncoder()
df["label_id"] = le.fit_transform(df["Label_EN"])

num_labels = len(le.classes_)
label_map = {i: n for i, n in enumerate(le.classes_)}
print(f"\n{num_labels} classes:")
for i, n in label_map.items():
    count = (df["label_id"] == i).sum()
    print(f"  {i}: {n}  ({count} samples)")

json.dump(label_map, open(os.path.join(OUTPUT_DIR, "label_mapping.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)


texts_all = df["Text"].tolist()
labels_all = df["label_id"].tolist()

from collections import Counter
label_counts = Counter(labels_all)
rare_ids = {k for k, v in label_counts.items() if v < 2}

if rare_ids:
    print(f"\nWarning: Removing {len(rare_ids)} rare classes (< 2 samples) for stratified split")
    keep_idx = [j for j, lab in enumerate(labels_all) if lab not in rare_ids]
    texts_all = [texts_all[j] for j in keep_idx]
    labels_all = [labels_all[j] for j in keep_idx]

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts_all, labels_all, test_size=0.20, stratify=labels_all, random_state=SEED
)
print(f"\nTrain: {len(train_texts)} | Test: {len(test_texts)}")

tokenizer = AutoTokenizer.from_pretrained(model_dir)

class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tok(str(self.texts[idx]), max_length=self.max_len,
                       padding="max_length", truncation=True, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

train_ds = IntentDataset(train_texts, train_labels, tokenizer, MAX_LEN)
test_ds  = IntentDataset(test_texts,  test_labels,  tokenizer, MAX_LEN)
train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_ld  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=num_labels)
model.to(DEVICE)

optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_ld) * EPOCHS
warmup = int(total_steps * 0.1)
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
loss_fn = nn.CrossEntropyLoss()

def evaluate(m, dl, dev):
    m.eval()
    all_p, all_l, total_l = [], [], 0.0
    with torch.no_grad():
        for b in dl:
            ids = b["input_ids"].to(dev); am = b["attention_mask"].to(dev); lb = b["labels"].to(dev)
            logits = m(input_ids=ids, attention_mask=am).logits
            total_l += loss_fn(logits, lb).item()
            preds = torch.argmax(logits, dim=-1)
            all_p.extend(preds.cpu().numpy()); all_l.extend(lb.cpu().numpy())
    acc = accuracy_score(all_l, all_p)
    _, _, f1m, _ = precision_recall_fscore_support(all_l, all_p, average="macro", zero_division=0)
    _, _, f1w, _ = precision_recall_fscore_support(all_l, all_p, average="weighted", zero_division=0)
    return {"loss": total_l/len(dl), "acc": acc, "f1_macro": f1m, "f1_weighted": f1w,
            "preds": all_p, "labels": all_l}

best_f1, best_ep, wait = 0.0, 0, 0
print("\n" + "=" * 50)
print("Training...")
print("=" * 50)

for ep in range(EPOCHS):
    model.train()
    ep_loss = 0.0
    pbar = tqdm(train_ld, desc=f"Epoch {ep+1}/{EPOCHS}")
    for b in pbar:
        ids = b["input_ids"].to(DEVICE); am = b["attention_mask"].to(DEVICE); lb = b["labels"].to(DEVICE)
        optimizer.zero_grad()
        loss = loss_fn(model(input_ids=ids, attention_mask=am).logits, lb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        ep_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    val = evaluate(model, test_ld, DEVICE)
    print(f"Epoch {ep+1} | Train Loss: {ep_loss/len(train_ld):.4f} | "
          f"Val Acc: {val['acc']:.4f} | W-F1: {val['f1_weighted']:.4f} | Best: {best_f1:.4f}")

    if val["f1_weighted"] > best_f1:
        best_f1, best_ep, wait = val["f1_weighted"], ep, 0
        # --- 保存（绕过 contiguous bug）---
        model.cpu()
        state = {k: v.contiguous() for k, v in model.state_dict().items()}
        torch.save(state, os.path.join(OUTPUT_DIR, "pytorch_model.bin"))
        model.config.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        model.to(DEVICE)
        print(f"  >> Best model saved (W-F1: {best_f1:.4f})")
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"Early stopping at Epoch {ep+1}")
            break

print("\n" + "=" * 50)
print("Final Evaluation")
print("=" * 50)


config = AutoConfig.from_pretrained(OUTPUT_DIR, num_labels=num_labels)
model_final = AutoModelForSequenceClassification.from_config(config)
state_dict = torch.load(os.path.join(OUTPUT_DIR, "pytorch_model.bin"), map_location="cpu")
model_final.load_state_dict(state_dict)
model_final.to(DEVICE)

final = evaluate(model_final, test_ld, DEVICE)

print(f"\nAccuracy:      {final['acc']:.4f}")
print(f"Macro F1:      {final['f1_macro']:.4f}")
print(f"Weighted F1:   {final['f1_weighted']:.4f}")

print("\nPer-Class:")
print(classification_report(
    final["labels"], final["preds"],
    target_names=[label_map[i] for i in range(num_labels)],
    digits=4, zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(final["labels"], final["preds"]))

summary = {
    "best_epoch": best_ep + 1,
    "best_weighted_f1": best_f1,
    "final_accuracy": final["acc"],
    "final_weighted_f1": final["f1_weighted"],
    "final_macro_f1": final["f1_macro"]
}
json.dump(summary, open(os.path.join(OUTPUT_DIR, "training_summary.json"), "w"), indent=2)
print(f"\nDone! Output: {OUTPUT_DIR}")
