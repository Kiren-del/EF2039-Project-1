"""
Whisper model analysis: follow one audio clip through the network and print every tensor shape.

Purpose : understand Whisper's input/output structure and inference steps (model analysis).
          Uses openai-whisper (PyTorch, installed from source) so each stage is visible:
          waveform -> padded 30 s -> log-mel spectrogram -> encoder output -> decoder logits
          -> decoded tokens -> text.
Inputs  : --audio  audio file (default samples/sample_lecture.wav)
          --model  Whisper model name (default base)
          --language (default ko)
Outputs : console report of shapes, model dimensions, parameter counts, language probabilities
          and decoded tokens; analysis/outputs/log_mel.png (log-mel image);
          analysis/outputs/tensor_shapes.txt (the same report as text).
Author  : Shim Gyuho (Part A - Whisper server & model)

Usage:
  python analysis/whisper_tensor_analysis.py --audio samples/sample_lecture.wav --model base
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # write the image to a file; no window needed
import matplotlib.pyplot as plt
import torch
import whisper

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "analysis" / "outputs"
report_lines = []


def report(text: str = "") -> None:
    """Print a line and keep it for tensor_shapes.txt."""
    print(text)
    report_lines.append(text)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description="Print Whisper tensor shapes stage by stage")
    parser.add_argument("--audio", default=str(PROJECT_ROOT / "samples" / "sample_lecture.wav"))
    parser.add_argument("--model", default="base")
    parser.add_argument("--language", default="ko")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 0. model architecture ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(args.model, device=device)
    dims = model.dims
    report(f"=== Whisper '{args.model}' on {device} ===")
    report(f"mel bins={dims.n_mels}, audio ctx={dims.n_audio_ctx}, text ctx={dims.n_text_ctx}, "
           f"vocab={dims.n_vocab}")
    report(f"encoder: {dims.n_audio_layer} layers, width {dims.n_audio_state}, {dims.n_audio_head} heads, "
           f"{count_parameters(model.encoder) / 1e6:.1f}M params")
    report(f"decoder: {dims.n_text_layer} layers, width {dims.n_text_state}, {dims.n_text_head} heads, "
           f"{count_parameters(model.decoder) / 1e6:.1f}M params")

    # ---- 1. raw waveform (16 kHz mono float32) ----
    waveform = whisper.load_audio(args.audio)
    report(f"\n1. waveform            {tuple(waveform.shape)}  ({len(waveform) / 16000:.1f} s at 16 kHz)")

    # ---- 2. pad or trim to exactly 30 s = 480,000 samples (Whisper's fixed window) ----
    padded = whisper.pad_or_trim(waveform)
    report(f"2. padded / trimmed     {tuple(padded.shape)}  (30 s window)")

    # ---- 3. log-mel spectrogram: 25 ms window, 10 ms hop -> 3000 frames ----
    log_mel = whisper.log_mel_spectrogram(padded, n_mels=dims.n_mels).to(device)
    report(f"3. log-mel spectrogram  {tuple(log_mel.shape)}  (mel bins x 10 ms frames)")

    # ---- 4. encoder: two conv layers (stride 2) halve the frames -> 1500 audio tokens ----
    with torch.no_grad():
        audio_features = model.encoder(log_mel.unsqueeze(0))
    report(f"4. encoder output       {tuple(audio_features.shape)}  (batch x audio tokens x width)")

    # ---- 5. language detection from the first decoder step ----
    _, language_probs = model.detect_language(log_mel)
    top_languages = sorted(language_probs.items(), key=lambda item: item[1], reverse=True)[:3]
    report("5. language probs      " + ", ".join(f"{code}={prob:.3f}" for code, prob in top_languages))

    # ---- 6. one decoder step: start-of-transcript tokens -> logits over the vocabulary ----
    tokenizer = whisper.tokenizer.get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                                                language=args.language, task="transcribe")
    start_tokens = torch.tensor([tokenizer.sot_sequence_including_notimestamps], device=device)
    with torch.no_grad():
        logits = model.decoder(start_tokens, audio_features)
    report(f"6. decoder input tokens {tuple(start_tokens.shape)}  {start_tokens[0].tolist()} "
           f"(<|startoftranscript|><|{args.language}|><|transcribe|><|notimestamps|>)")
    report(f"   decoder logits       {tuple(logits.shape)}  (batch x tokens x vocabulary)")

    # ---- 7. full greedy decoding of the 30 s window ----
    options = whisper.DecodingOptions(language=args.language, without_timestamps=True,
                                      fp16=(device == "cuda"))
    result = whisper.decode(model, log_mel, options)
    report(f"7. decoded tokens       {len(result.tokens)} tokens, first 12: {result.tokens[:12]}")
    # Byte-level BPE: one Korean syllable (3 UTF-8 bytes) can span two tokens, shown as "?"
    report(f"   token pieces         {[tokenizer.decode([token]).replace(chr(0xFFFD), '?') for token in result.tokens[:12]]}")
    report(f"   avg log-prob         {result.avg_logprob:.3f}, no-speech prob {result.no_speech_prob:.3f}")
    report(f"   text                 {result.text}")

    # ---- save the log-mel image and the text report ----
    plt.figure(figsize=(12, 3.5))
    plt.imshow(log_mel.cpu().numpy(), aspect="auto", origin="lower", cmap="magma")
    plt.title(f"Log-mel spectrogram (first 30 s) - input to the Whisper encoder {tuple(log_mel.shape)}")
    plt.xlabel("frame (10 ms)")
    plt.ylabel("mel bin")
    plt.colorbar(label="log power (normalized)")
    plt.tight_layout()
    image_path = OUTPUT_DIR / "log_mel.png"
    plt.savefig(image_path, dpi=120)
    (OUTPUT_DIR / "tensor_shapes.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nsaved {image_path} and {OUTPUT_DIR / 'tensor_shapes.txt'}")


if __name__ == "__main__":
    main()
