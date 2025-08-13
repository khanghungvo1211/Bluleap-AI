# BLULEAP Speech-to-Text Assignment – Version 1

## 📌 Overview
This repository contains my implementation of the **Speech-to-Text (STT)** pipeline for the BLULEAP internship screening assignment.  
The system uses **OpenAI Whisper** to transcribe audio from the **LibriSpeech** dataset into text, and evaluates performance using **Word Error Rate (WER)** and **Character Error Rate (CER)**.

## 📂 Project Structure
```
.
├── scripts/
│   ├── transcribe.py      # Main transcription script
│   ├── evaluate.py        # WER & CER evaluation
├── utils/
│   ├── audio.py           # Audio loading & preprocessing
├── outputs/               # Generated predictions & reports (ignored in Git)
├── data/                  # Dataset storage (ignored in Git)
└── README.md
```

## ⚙️ Requirements
- Python 3.9+
- Install dependencies:
```bash
pip install -r requirements.txt
```
Key packages:
- `whisper`
- `torch`
- `tqdm`
- `soundfile`
- `numpy`

## 📥 Dataset
This version uses the **LibriSpeech dev-clean** split from [OpenSLR SLR12](https://www.openslr.org/12).  
Download & extract into the `data/` folder:
```
data/LibriSpeech/dev-clean/...
```

## 🚀 Usage

### 1. Transcription
Run `transcribe.py` on the dataset:
```bash
python scripts/transcribe.py \
  --data_root data/LibriSpeech/dev-clean \
  --output outputs/dev-clean_base.jsonl \
  --model base \
  --device auto
```
**Arguments:**
- `--data_root`: Path to dataset split.
- `--output`: Output file (JSONL).
- `--model`: Whisper model size (`tiny`, `base`, `small`, `medium`, `large`).
- `--device`: `auto`, `cpu`, `cuda`, `mps`.
- `--beam_size`: Beam search width (default: 1).
- `--best_of`: Best-of sampling candidates (default: 1).

### 2. Evaluation
Evaluate predictions with `evaluate.py`:
```bash
python scripts/evaluate.py \
  --pred outputs/dev-clean_base.jsonl \
  --report outputs/dev-clean_base_report.json
```

Sample output:
```json
{
  "num_utt": 2703,
  "wer": 0.0581,
  "cer": 0.02386,
  "computed_in_sec": 0.26
}
```

## 📊 Results (Version 1)
| Model | Beam Size | WER (%) | CER (%) | Notes |
|-------|-----------|---------|---------|-------|
| base  | 1         | 5.81    | 2.39    | Baseline |

## 📌 Next Steps (Planned Improvements)
- Increase beam search for better accuracy.
- Add noise reduction preprocessing.
- Experiment with multilingual transcription.
- Build a simple web demo using Streamlit.
- Optimize for resource-constrained devices.

## 📝 License
This project is for the BLULEAP internship screening assignment and is not intended for commercial use.
