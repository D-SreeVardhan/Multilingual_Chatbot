"""
Web UI for NLP Voice Doubt Solver (Indian languages).
Run: python app.py  then open http://127.0.0.1:5050
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, render_template, request, jsonify, send_from_directory, url_for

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


@app.route("/api/run", methods=["POST"])
def run_pipeline_api():
    target = request.form.get("target_lang", "hin_Deva")
    if target not in [c for _, c in SUPPORTED_LANGS]:
        target = "hin_Deva"

    input_text = (request.form.get("input_text") or "").strip()
    use_text = bool(input_text)

    if use_text:
        upload_path = None
    else:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file or text provided"}), 400
        f = request.files["audio"]
        if f.filename == "":
            return jsonify({"error": "No file selected"}), 400
        if not (f.filename or "").lower().endswith(".wav"):
            return jsonify({"error": "Only .wav files are supported"}), 400
        suffix = Path(f.filename).suffix or ".wav"
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        f.save(upload_path)

    output_wav = OUTPUT_DIR / f"reply_{uuid.uuid4().hex}.wav"

    try:
        from src.pipeline.run_inference import run_pipeline
        result = run_pipeline(
            audio_path=str(upload_path) if upload_path else None,
            input_text=input_text if use_text else None,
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
