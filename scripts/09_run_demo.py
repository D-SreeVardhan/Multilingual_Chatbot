from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import os
import subprocess
import wave

from src.pipeline.run_inference import run_pipeline

SUPPORTED_TARGET_LANGS = {
    "1": ("English", "eng_Latn"),
    "2": ("Hindi", "hin_Deva"),
    "3": ("Tamil", "tam_Taml"),
    "4": ("Telugu", "tel_Telu"),
    "5": ("Kannada", "kan_Knda"),
}


def _resolve_target_lang(target_lang: str | None, interactive: bool) -> str:
    if target_lang:
        return target_lang
    if not interactive:
        return "hin_Deva"
    print("Select output language:")
    for key, (name, code) in SUPPORTED_TARGET_LANGS.items():
        print(f"{key}) {name} ({code})")
    try:
        choice = input("Enter choice number [default 2]: ").strip() or "2"
    except EOFError:
        choice = "2"
    if choice in SUPPORTED_TARGET_LANGS:
        return SUPPORTED_TARGET_LANGS[choice][1]
    print("Invalid choice. Using Hindi (hin_Deva).")
    return "hin_Deva"


def _record_from_mic(output_wav: Path, seconds: int, sample_rate: int) -> Path:
    try:
        import sounddevice as sd
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Microphone mode requires `sounddevice`. Install it with "
            "`.venv\\Scripts\\python.exe -m pip install sounddevice`."
        ) from exc

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    frames = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    with wave.open(str(output_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(frames.tobytes())
    return output_wav


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Run end-to-end voice doubt solver.")
    parser.add_argument(
        "--audio",
        default="data/raw/asr/sample1.wav",
        help="Path to input audio file. Defaults to data/raw/asr/sample1.wav",
    )
    parser.add_argument("--config", default="configs/pipeline.yaml", help="Pipeline config path.")
    parser.add_argument("--json", action="store_true", help="Print full JSON output.")
    parser.add_argument("--play", dest="play", action="store_true", help="Auto-open generated audio file on Windows.")
    parser.add_argument("--no-play", dest="play", action="store_false", help="Disable auto-play.")
    parser.add_argument(
        "--target-lang",
        default=None,
        help="Override target reply language code (example: hin_Deva, eng_Latn, tam_Taml).",
    )
    parser.add_argument("--list-languages", action="store_true", help="List supported output language choices and exit.")
    parser.add_argument(
        "--interactive-lang",
        action="store_true",
        help="Prompt language selection if --target-lang is not provided.",
    )
    parser.add_argument("--mic", dest="mic", action="store_true", help="Record from microphone and use it as input audio.")
    parser.add_argument("--no-mic", dest="mic", action="store_false", help="Disable microphone mode and use --audio.")
    parser.add_argument("--mic-seconds", type=int, default=6, help="Recording duration (seconds) for --mic.")
    parser.add_argument(
        "--mic-output",
        default="artifacts/inputs/mic_input.wav",
        help="Where to save the microphone recording when --mic is used.",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow demo fallback behavior when real model dependencies are missing.",
    )
    parser.add_argument(
        "--strict-real",
        action="store_true",
        help="Require all real model dependencies; fail if any stage is in fallback mode.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Path for the reply WAV file (default: artifacts/outputs/reply.wav).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="Device for models (default: cpu). Use cuda if GPU is available.",
    )
    parser.set_defaults(mic=True, play=True, interactive_lang=True)
    args = parser.parse_args()

    if args.list_languages:
        for key, (name, code) in SUPPORTED_TARGET_LANGS.items():
            print(f"{key}) {name} -> {code}")
        return

    target_lang = _resolve_target_lang(args.target_lang, args.interactive_lang)

    if args.mic:
        if args.mic_seconds <= 0:
            raise SystemExit("--mic-seconds must be > 0.")
        print(f"Recording from microphone for {args.mic_seconds}s...")
        audio_path = _record_from_mic(Path(args.mic_output), args.mic_seconds, sample_rate=16000)
        print(f"Recorded input: {audio_path}")
    else:
        audio_path = Path(args.audio)

    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")

    strict_real = args.strict_real and not args.allow_fallback
    result = run_pipeline(
        audio_path=str(audio_path),
        pipeline_config_path=args.config,
        output_language_override=target_lang,
        output_audio_path=args.output,
        device=args.device,
        strict_real=strict_real,
    )
    output_audio = result.get("output_audio_path", "")
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("Input Text (ASR):", result.get("asr_text", ""))
        print("Detected Language:", result.get("detected_language", ""))
        print("Question in English:", result.get("question_english", ""))
        print(
            f"Reply Text ({result.get('target_language_code', '')}):",
            result.get("answer_target_language", ""),
        )
        print("Reply Audio:", output_audio)

    if args.play and output_audio:
        played = False
        if os.name == "nt":
            try:
                import winsound
                winsound.PlaySound(str(output_audio), winsound.SND_FILENAME)
                played = True
            except Exception:
                try:
                    os.startfile(output_audio)  # type: ignore[attr-defined]
                    played = True
                except Exception:
                    pass
        if not played:
            for cmd in (["afplay", output_audio], ["aplay", output_audio], ["ffplay", "-nodisp", "-autoexit", output_audio], ["mpv", "--no-video", output_audio]):
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                    played = True
                    break
                except (FileNotFoundError, subprocess.CalledProcessError):
                    continue
        if not played:
            print("Could not play audio. Output file:", output_audio)


if __name__ == "__main__":
    main()


