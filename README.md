# HLF: Hybrid Learning Framework for Patient Intent Classification

Code and data for "Mapping Clinical Intent in Internet Hospitals: Identifying and Profiling Patient Demand via Natural Language Processing."

## Contents

| File | Description |
|---|---|
| `train.py` | MacBERT fine-tuning script |
| `inference_hlf.py` | HLF inference for in-domain and external validation |
| `inference_llm.py` | Qwen2.5-7B and HuatuoGPT-II zero-shot inference |
| `data/haodf_urls_labels.csv` | External validation URLs and labels (N=497) |
| `data/indomain_exemplars.csv` | De-identified examples from the primary dataset |
| `data/dataset_statistics.csv` | Per-category sample counts and text-length summary |
| `model/label_mapping.json` | Eight-category label mapping |
| `requirements.txt` | Python dependencies |

## Environment

```bash
pip install -r requirements.txt
