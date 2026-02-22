"""
Web UI for NLP Voice Doubt Solver (Indian languages).
Run: python app.py  then open http://127.0.0.1:5050
"""

from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

# Project root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from queue import Empty, Queue

from flask import Flask, Response, render_template, request, jsonify, send_from_directory, url_for

app = Flask(__name__, static_folder="web/static", template_folder="web/templates")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB
UPLOAD_DIR = ROOT / "artifacts" / "inputs" / "web"
OUTPUT_DIR = ROOT / "artifacts" / "outputs" / "web"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_LANGS = [
    ("Hindi", "hin_Deva"),
    ("Tamil", "tam_Taml"),
    ("Telugu", "tel_Telu"),
    ("Kannada", "kan_Knda"),
    ("English", "eng_Latn"),
]


@app.route("/")
def index():
    return render_template("index.html", languages=SUPPORTED_LANGS)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


def _webm_to_wav(webm_path: Path, wav_path: Path) -> bool:
    """Convert webm/opus recording to mono WAV using ffmpeg. Returns True on success."""
    import shutil
    import subprocess
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(webm_path), "-ac", "1", "-ar", "16000", str(wav_path)],
            capture_output=True,
            timeout=30,
            check=True,
        )
        return wav_path.exists()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _run_pipeline_with_stream(
    target: str,
    use_text: bool,
    input_text: str,
    upload_path: Path | None,
    raw_audio: tuple | None,
    output_wav: Path,
    queue: Queue,
) -> None:
    """Run pipeline and push (step, data) to queue for streaming. Runs in a thread."""
    try:
        from src.pipeline.run_inference import run_pipeline

        def on_step(step: str, data: dict) -> None:
            queue.put((step, data))

        run_pipeline(
            audio_path=str(upload_path) if upload_path else None,
            input_text=input_text if use_text else None,
            raw_audio=raw_audio,
            pipeline_config_path="configs/pipeline.yaml",
            output_language_override=target,
            output_audio_path=str(output_wav),
            device="cpu",
            strict_real=False,
            step_callback=on_step,
        )
    except Exception as e:
        queue.put(("error", {"error": str(e)}))


@app.route("/api/run_stream", methods=["POST"])
def run_pipeline_stream_api():
    """Stream pipeline steps as SSE: transcript → question_english → answer_english → done."""
    target = request.form.get("target_lang", "hin_Deva")
    if target not in [c for _, c in SUPPORTED_LANGS]:
        target = "hin_Deva"

    input_text = (request.form.get("input_text") or "").strip()
    use_text = bool(input_text)

    if use_text:
        upload_path = None
        temp_webm_path = None
    else:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file or text provided"}), 400
        f = request.files["audio"]
        if f.filename == "":
            return jsonify({"error": "No file selected"}), 400
        suffix = (Path(f.filename).suffix or ".wav").lower()
        is_wav = suffix == ".wav"
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        f.save(upload_path)
        temp_webm_path = None
        if not is_wav:
            wav_path = UPLOAD_DIR / f"{upload_path.stem}.wav"
            if not _webm_to_wav(upload_path, wav_path):
                try:
                    upload_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return (
                    jsonify({"error": "Could not convert recording to audio. Install ffmpeg (e.g. brew install ffmpeg)."}),
                    400,
                )
            temp_webm_path = upload_path
            upload_path = wav_path

    raw_audio = None
    if not use_text and upload_path and upload_path.suffix.lower() == ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(str(upload_path), dtype="float32", always_2d=False)
            raw_audio = (data, sr)
        except Exception:
            pass

    output_wav = OUTPUT_DIR / f"reply_{uuid.uuid4().hex}.wav"
    stream_queue = Queue()

    def generate():
        import threading
        thread = threading.Thread(
            target=_run_pipeline_with_stream,
            args=(target, use_text, input_text, upload_path, raw_audio, output_wav, stream_queue),
            daemon=True,
        )
        thread.start()
        try:
            while True:
                try:
                    # 15 min: first request may load HF LLM (1.5B) + TTS; later requests are faster
                    step, data = stream_queue.get(timeout=900)
                except Empty:
                    yield "data: " + json.dumps({"error": "Pipeline timed out"}) + "\n\n"
                    break
                if step == "error":
                    yield "data: " + json.dumps({"error": data.get("error", "Unknown error")}) + "\n\n"
                    break
                if step == "done":
                    audio_url = None
                    if data.get("output_audio_path") and Path(data["output_audio_path"]).exists():
                        # Build URL without url_for so we don't need app context inside the generator
                        audio_url = "/outputs/" + Path(data["output_audio_path"]).name
                    payload = {**data, "audio_url": audio_url}
                    yield "data: " + json.dumps(payload) + "\n\n"
                    break
                yield "data: " + json.dumps(data) + "\n\n"
        finally:
            if not use_text and upload_path and upload_path.exists():
                try:
                    upload_path.unlink(missing_ok=True)
                except Exception:
                    pass
            if temp_webm_path is not None and getattr(temp_webm_path, "exists", lambda: False)() and temp_webm_path.exists():
                try:
                    temp_webm_path.unlink(missing_ok=True)
                except Exception:
                    pass

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/run", methods=["POST"])
def run_pipeline_api():
    target = request.form.get("target_lang", "hin_Deva")
    if target not in [c for _, c in SUPPORTED_LANGS]:
        target = "hin_Deva"

    input_text = (request.form.get("input_text") or "").strip()
    use_text = bool(input_text)

    if use_text:
        upload_path = None
        temp_webm_path = None
    else:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file or text provided"}), 400
        f = request.files["audio"]
        if f.filename == "":
            return jsonify({"error": "No file selected"}), 400
        suffix = (Path(f.filename).suffix or ".wav").lower()
        is_wav = suffix == ".wav"
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        f.save(upload_path)
        temp_webm_path = None
        if not is_wav:
            wav_path = UPLOAD_DIR / f"{upload_path.stem}.wav"
            if not _webm_to_wav(upload_path, wav_path):
                try:
                    upload_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return (
                    jsonify({"error": "Could not convert recording to audio. Install ffmpeg (e.g. brew install ffmpeg)."}),
                    400,
                )
            temp_webm_path = upload_path
            upload_path = wav_path

    raw_audio = None
    if not use_text and upload_path and upload_path.suffix.lower() == ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(str(upload_path), dtype="float32", always_2d=False)
            raw_audio = (data, sr)
        except Exception:
            pass

    output_wav = OUTPUT_DIR / f"reply_{uuid.uuid4().hex}.wav"

    try:
        from src.pipeline.run_inference import run_pipeline
        result = run_pipeline(
            audio_path=str(upload_path) if upload_path else None,
            input_text=input_text if use_text else None,
            raw_audio=raw_audio,
            pipeline_config_path="configs/pipeline.yaml",
            output_language_override=target,
            output_audio_path=str(output_wav),
            device="cpu",
            strict_real=False,
        )
    except RuntimeError as e:
        msg = str(e)
        if "Hugging Face is unreachable" in msg or "unreachable" in msg.lower():
            return jsonify({"error": msg}), 503
        return jsonify({"error": msg}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if not use_text and upload_path:
            try:
                upload_path.unlink(missing_ok=True)
            except Exception:
                pass
            if temp_webm_path and temp_webm_path.exists():
                try:
                    temp_webm_path.unlink(missing_ok=True)
                except Exception:
                    pass

    audio_url = None
    if result.get("output_audio_path") and output_wav.exists():
        audio_url = url_for("serve_output", filename=output_wav.name)
    payload = {
        "asr_text": result.get("asr_text", ""),
        "detected_language": result.get("detected_language", ""),
        "question_english": result.get("question_english", ""),
        "answer_english": result.get("answer_english", ""),
        "answer_target_language": result.get("answer_target_language", ""),
        "target_language_code": result.get("target_language_code", ""),
        "audio_url": audio_url,
    }
    if result.get("tts_unavailable"):
        payload["tts_unavailable"] = True
        payload["tts_error"] = result.get("tts_error") or "Audio could not be generated."
    return jsonify(payload)


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename, mimetype="audio/wav")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
