"""Open-domain question answering via local LLM (Ollama or Hugging Face). No API cost."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Default prompt for full, detailed answers; encourages factuality and reduces hallucination.
DEFAULT_SYSTEM = (
    "You are a helpful assistant. Answer the question fully and in detail. "
    "If the question has multiple parts, answer every part. "
    "Give a clear, informative paragraph or a few sentences—not just one word or one name. "
    "Be factual: only state things you are confident are true. Do not invent names, dates, relationships, or band members. "
    "If you are not sure about something, say so instead of guessing. "
    "Do not add preamble like 'Sure!' or 'Here is the answer'; go straight to the answer."
)


def _answer_via_ollama(
    question: str,
    *,
    url: str = "http://127.0.0.1:11434",
    model: str = "llama3.2",
    timeout: int = 120,
    system: str = DEFAULT_SYSTEM,
    num_predict: int = 512,
) -> str | None:
    """Call Ollama /api/generate. Returns None if Ollama is unavailable or errors."""
    try:
        import urllib.request

        prompt = f"{system}\n\nQuestion: {question}\n\nAnswer:"
        body = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": num_predict},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{url.rstrip('/')}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        reply = (data.get("response") or "").strip()
        return reply if reply else None
    except Exception as e:
        logger.debug("Ollama request failed: %s", e)
        return None


def _answer_via_ollama_stream(
    question: str,
    stream_callback: Any,
    *,
    url: str = "http://127.0.0.1:11434",
    model: str = "llama3.2",
    timeout: int = 120,
    system: str = DEFAULT_SYSTEM,
    num_predict: int = 512,
) -> str | None:
    """Call Ollama with stream=True; call stream_callback(delta) for each chunk. Returns full reply or None."""
    try:
        import http.client

        prompt = f"{system}\n\nQuestion: {question}\n\nAnswer:"
        body = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.3, "num_predict": num_predict},
            }
        )
        use_https = url.strip().lower().startswith("https")
        host = url.replace("http://", "").replace("https://", "").split("/")[0]
        port = 11434
        if ":" in host:
            host, port = host.rsplit(":", 1)
            port = int(port)
        conn = (http.client.HTTPSConnection if use_https else http.client.HTTPConnection)(host, port=port, timeout=timeout)
        conn.request("POST", "/api/generate", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            conn.close()
            return None
        full = []
        buf = b""
        while True:
            chunk = resp.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                delta = data.get("response") or ""
                if delta:
                    stream_callback(delta)
                    full.append(delta)
                if data.get("done"):
                    conn.close()
                    return "".join(full).strip() or None
        if buf.strip():
            try:
                data = json.loads(buf.decode("utf-8"))
                delta = data.get("response") or ""
                if delta:
                    stream_callback(delta)
                    full.append(delta)
            except json.JSONDecodeError:
                pass
        conn.close()
        return "".join(full).strip() if full else None
    except Exception as e:
        logger.debug("Ollama stream failed: %s", e)
        return None


def _run_hf_inference(
    question: str,
    *,
    model: Any,
    tokenizer: Any,
    device: str = "cpu",
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    system: str = DEFAULT_SYSTEM,
) -> str | None:
    """Run one inference with an already-loaded HF model and tokenizer."""
    try:
        prompt = f"{system}\n\nQuestion: {question}\n\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        if device == "cpu":
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
        else:
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            pad_token_id=pad_id,
        )
        reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return reply.strip() if reply else None
    except Exception as e:
        logger.debug("HF inference failed: %s", e)
        return None


def _run_hf_inference_stream(
    question: str,
    stream_callback: Any,
    *,
    model: Any,
    tokenizer: Any,
    device: str = "cpu",
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    system: str = DEFAULT_SYSTEM,
) -> str | None:
    """Run HF inference with token streaming; call stream_callback(delta) for each new token. Returns full reply."""
    try:
        from transformers import TextIteratorStreamer
        import threading

        prompt = f"{system}\n\nQuestion: {question}\n\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        if device == "cpu":
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
        else:
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        pad_id = tokenizer.eos_token_id or tokenizer.pad_token_id or 0

        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True, skip_prompt=True)
        gen_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "temperature": temperature if temperature > 0 else 1.0,
            "pad_token_id": pad_id,
            "streamer": streamer,
        }

        def run_generate():
            model.generate(**gen_kwargs)

        thread = threading.Thread(target=run_generate)
        thread.start()
        full = []
        for token in streamer:
            stream_callback(token)
            full.append(token)
        thread.join()
        return "".join(full).strip() if full else None
    except Exception as e:
        logger.debug("HF stream inference failed: %s", e)
        return None


class OpenDomainLLM:
    """Answer questions using Ollama (preferred) or a local Hugging Face model. No paid APIs."""

    def __init__(
        self,
        ollama_url: str = "http://127.0.0.1:11434",
        ollama_model: str = "llama3.2",
        ollama_timeout_seconds: int = 120,
        ollama_num_predict: int = 512,
        hf_fallback_model: str = "Qwen/Qwen2-0.5B-Instruct",
        hf_max_new_tokens: int = 512,
        hf_temperature: float = 0.3,
        device: str = "cpu",
    ) -> None:
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.ollama_timeout = ollama_timeout_seconds
        self.ollama_num_predict = ollama_num_predict
        self.hf_model = hf_fallback_model
        self.hf_max_new_tokens = hf_max_new_tokens
        self.hf_temperature = hf_temperature
        self.device = device
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None

    def _ensure_hf_loaded(self) -> bool:
        """Load HF model and tokenizer once on first fallback use. Returns True if ready."""
        if self._hf_model is not None and self._hf_tokenizer is not None:
            return True
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            logger.info("Loading Hugging Face fallback model: %s", self.hf_model)
            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.hf_model, trust_remote_code=True)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.hf_model,
                torch_dtype=torch.float32 if self.device == "cpu" else torch.float16,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
            )
            if self.device == "cpu":
                self._hf_model = self._hf_model.to("cpu")
            return True
        except Exception as e:
            logger.warning("Failed to load HF fallback model: %s", e)
            return False

    def answer(self, question: str) -> str:
        """Return a detailed answer. Uses Ollama first, then HF if needed."""
        q = (question or "").strip()
        if not q:
            return "No question provided."

        reply = _answer_via_ollama(
            q,
            url=self.ollama_url,
            model=self.ollama_model,
            timeout=self.ollama_timeout,
            num_predict=self.ollama_num_predict,
        )
        if reply:
            return reply

        if not self._ensure_hf_loaded():
            return "Sorry, I could not generate an answer. Start Ollama (e.g. ollama run llama3.2) or check that the fallback model can load."

        temperature = min(self.hf_temperature, 0.2)
        reply = _run_hf_inference(
            q,
            model=self._hf_model,
            tokenizer=self._hf_tokenizer,
            device=self.device,
            max_new_tokens=self.hf_max_new_tokens,
            temperature=temperature,
        )
        if reply:
            return reply

        return "Sorry, I could not generate an answer."

    def answer_stream(self, question: str, stream_callback: Any) -> str:
        """Same as answer() but calls stream_callback(delta) for each token/chunk. Returns full answer."""
        q = (question or "").strip()
        if not q:
            return "No question provided."

        reply = _answer_via_ollama_stream(
            q,
            stream_callback,
            url=self.ollama_url,
            model=self.ollama_model,
            timeout=self.ollama_timeout,
            num_predict=self.ollama_num_predict,
        )
        if reply:
            return reply

        if not self._ensure_hf_loaded():
            return "Sorry, I could not generate an answer. Start Ollama (e.g. ollama run llama3.2) or check that the fallback model can load."

        temperature = min(self.hf_temperature, 0.2)
        reply = _run_hf_inference_stream(
            q,
            stream_callback,
            model=self._hf_model,
            tokenizer=self._hf_tokenizer,
            device=self.device,
            max_new_tokens=self.hf_max_new_tokens,
            temperature=temperature,
        )
        if reply:
            return reply

        return "Sorry, I could not generate an answer."
