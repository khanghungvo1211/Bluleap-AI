import argparse
import gradio as gr
import whisper
import torch
from utils.audio import load_audio_mono_16k

def build_interface(model_name: str, device: str):
    if device == "auto":
        if torch.cuda.is_available():
            device_resolved = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device_resolved = "mps"
        else:
            device_resolved = "cpu"
    else:
        device_resolved = device

    model = whisper.load_model(model_name, device=device_resolved)

    def transcribe_fn(audio_path, language):
        if not audio_path:
            return ""
        audio = load_audio_mono_16k(audio_path)
        result = model.transcribe(audio, language=language if language else None)
        return result.get("text", "")

    with gr.Blocks() as demo:
        gr.Markdown("# 🎙️ Whisper STT Demo")
        with gr.Row():
            audio = gr.Audio(label="Upload audio", type="filepath")
            language = gr.Textbox(label="Language code (optional, e.g., en, vi)")
        out = gr.Textbox(label="Transcript")
        btn = gr.Button("Transcribe")
        btn.click(fn=transcribe_fn, inputs=[audio, language], outputs=[out])
    return demo

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="base")
    ap.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    demo = build_interface(args.model, args.device)
    demo.launch(share=args.share)

if __name__ == "__main__":
    main()
