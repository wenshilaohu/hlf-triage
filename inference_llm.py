

import json, gc
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from modelscope import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HAODF_PATH = "data/标1-4.csv"        # ← 改路径

CN_TO_EN = {
    "初次咨询": "Initial Symptom Inquiry",
    "疾病康复远程指导": "Rehabilitation Guidance",
    "已经确诊的疾病线上复查": "Post-diagnosis Follow-up",
    "持已有报告线上解读": "Test Report Interpretation",
    "预约名医/熟悉医生的线下号源": "Specific Provider Access",
    "慢病/其他疾病续方": "Prescription Renewal",
    "事务性需求": "Administrative Request",
    "线上开单预约检查": "Test Scheduling & Ordering"
}

CATEGORIES_EN = [
    "Initial Symptom Inquiry", "Test Report Interpretation",
    "Prescription Renewal", "Post-diagnosis Follow-up",
    "Rehabilitation Guidance", "Test Scheduling & Ordering",
    "Administrative Request", "Specific Provider Access"
]

print(f"Device: {DEVICE}")


df = pd.read_csv(HAODF_PATH, encoding="gb18030")
df["Label_EN"] = df[LABEL_COL].map(CN_TO_EN)
df = df.dropna(subset=["Label_EN"]).reset_index(drop=True)
print(f"Loaded {len(df)} rows")

def build_prompt(text):
    cat_list = "\n".join([f"- {c}" for c in CATEGORIES_EN])
    return (
        "Role: You are a professional medical triage assistant.\n"
        f"Task: Classify the following patient inquiry into exactly one of the eight categories:\n"
        f"{cat_list}\n\n"
        f"Patient Inquiry: {text}\n\n"
        "Output: Category Name Only."
    )

def match_label(raw):
    p = raw.strip()
    for i, c in enumerate(CATEGORIES_EN):
        if p.lower() == c.lower(): return i
    for cn, en in CN_TO_EN.items():
        if p == cn: return CATEGORIES_EN.index(en)
    pu = p.upper()
    for i, c in enumerate(CATEGORIES_EN):
        if c.upper() in pu or pu in c.upper(): return i
    kw = [
        ["SYMPTOM", "INITIAL", "NEW", "FIRST", "初次", "咨询"],
        ["REPORT", "TEST", "LAB", "报告", "解读"],
        ["PRESCRIPTION", "RENEWAL", "REFILL", "续方", "开药", "慢病"],
        ["FOLLOW", "POST", "CHECKUP", "复查", "随访", "确诊"],
        ["REHABILITATION", "RECOVERY", "EXERCISE", "康复", "恢复"],
        ["SCHEDULING", "ORDER", "BOOK", "预约", "开单", "检查预约"],
        ["ADMINISTRATIVE", "INSURANCE", "BILL", "事务", "行政"],
        ["SPECIFIC", "PROVIDER", "DOCTOR", "EXPERT", "名医", "指定"]
    ]
    for i, kws in enumerate(kw):
        if any(k in pu or k in p for k in kws): return i
    return 0

def infer(model, tokenizer, texts, name):
    preds = []
    for i, t in enumerate(texts):
        prompt = build_prompt(str(t))
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, temperature=0.01,
                                do_sample=True, pad_token_id=tokenizer.eos_token_id)
        resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        ans = resp.strip().split("\n")[0].strip('.-* "\'`')
        preds.append(ans)
        if (i+1) % 100 == 0:
            print(f"  [{name}] {i+1}/{len(texts)}")
    return preds

MODELS = {
    "Qwen2.5-7B":  "qwen/Qwen2.5-7B-Instruct",
    "HuatuoGPT-II": "FreedomIntelligence/HuatuoGPT-o1-7B"  # ← 确认实际 ModelScope ID
}

for model_name, model_id in MODELS.items():
    print(f"\n{'='*60}")
    print(f"Loading {model_name} from ModelScope: {model_id}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    print("Model loaded.")

    raw = infer(model, tokenizer, df["detail"].tolist(), model_name)
    pred_ids = [match_label(p) for p in raw]
    true_ids = [CATEGORIES_EN.index(t) for t in df["Label_EN"]]

    acc = accuracy_score(true_ids, pred_ids)
    _, _, f1m, _ = precision_recall_fscore_support(true_ids, pred_ids, average="macro", zero_division=0)
    _, _, f1w, _ = precision_recall_fscore_support(true_ids, pred_ids, average="weighted", zero_division=0)

    print(f"\n{model_name} — Haodf (N={len(df)})")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Macro F1:    {f1m:.4f}")
    print(f"Weighted F1: {f1w:.4f}")

    json.dump({"model": model_name, "n": len(df), "accuracy": acc, "macro_f1": f1m, "weighted_f1": f1w},
              open(f"haodf_{model_name}.json", "w"), indent=2)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

print("\nDone!")
