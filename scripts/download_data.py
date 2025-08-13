import argparse
import subprocess
from pathlib import Path

URLS = {
    "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "dev-other": "https://www.openslr.org/resources/12/dev-other.tar.gz",
    "test-other": "https://www.openslr.org/resources/12/test-other.tar.gz",
}

def run(cmd):
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="data", help="Download root")
    ap.add_argument("--split", type=str, default="dev-clean", choices=list(URLS.keys()))
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    url = URLS[args.split]
    tar_path = root / f"{args.split}.tar.gz"

    if not tar_path.exists():
        run(["curl", "-L", "-o", str(tar_path), url])
    else:
        print(f"Found {tar_path}, skipping download.")

    run(["tar", "-xzf", str(tar_path), "-C", str(root)])
    print("Done. Data at:", root / "LibriSpeech" / args.split)

if __name__ == "__main__":
    main()
