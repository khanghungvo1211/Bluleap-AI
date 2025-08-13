import argparse, json, time
from pathlib import Path
import whisper
import torch
from tqdm import tqdm
from utils.audio import load_audio_mono_16k

def iter_librispeech(root: Path):
    # Expect: root/<speaker>/<chapter>/<utt>.flac and CHAPTER.trans.txt
    for speaker_dir in sorted(root.glob("*")):
        if not speaker_dir.is_dir():
            continue
        for chapter_dir in sorted(speaker_dir.glob("*")):
            if not chapter_dir.is_dir():
                continue

            refs = {}
            for tf in chapter_dir.glob("*.trans.txt"):
                for line in tf.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.strip().split()
                    utt_id = parts[0]
                    refs[utt_id] = " ".join(parts[1:])

            for flac_path in sorted(chapter_dir.glob("*.flac")):
                utt_id = flac_path.stem
                yield str(flac_path), refs.get(utt_id, "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True,
                    help="Path to LibriSpeech split (e.g., data/LibriSpeech/dev-clean)")
    ap.add_argument("--output", type=str, required=True, help="JSONL output path")
    ap.add_argument("--model", type=str, default="base",
                    help="Whisper size: tiny, base, small, medium, large")
    ap.add_argument("--language", type=str, default=None, help="Force language (e.g., en, vi)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    ap.add_argument("--beam_size", type=int, default=1)
    ap.add_argument("--best_of", type=int, default=1)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"Loading Whisper model: {args.model} on {device}")
    model = whisper.load_model(args.model, device=device)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    n = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for audio_path, ref in tqdm(iter_librispeech(Path(args.data_root))):
            audio = load_audio_mono_16k(audio_path)
            result = model.transcribe(
                audio, language=args.language, beam_size=args.beam_size, best_of=args.best_of
            )
            hyp = (result.get("text") or "").strip()
            entry = {
                "utt": audio_path,
                "ref": ref,
                "hyp": hyp,
                "language": result.get("language"),
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            n += 1

    dur = time.time() - start
    print(f"Wrote {n} items to {out_path} in {dur:.1f}s.")

if __name__ == "__main__":
    main()
