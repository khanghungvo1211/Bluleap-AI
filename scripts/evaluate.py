import argparse, json, time, re
from jiwer import wer, cer

def normalize(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=str, required=True, help="JSONL predictions with fields: ref, hyp")
    ap.add_argument("--report", type=str, required=True, help="Output report JSON path")
    args = ap.parse_args()

    refs, hyps = [], []
    n = 0
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            refs.append(normalize(item.get("ref", "")))
            hyps.append(normalize(item.get("hyp", "")))
            n += 1

    start = time.time()
    WER = wer(refs, hyps)
    CER = cer(refs, hyps)
    dur = time.time() - start

    report = {
        "num_utt": n,
        "wer": WER,
        "cer": CER,
        "computed_in_sec": dur,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
