"""Open-domain question answering via local LLM (Ollama or Hugging Face). No API cost."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Default prompt for full, detailed answers (address every part of the question).
DEFAULT_SYSTEM = (
    "You are a helpful assistant. Answer the question fully and in detail. "
    "If the question has multiple parts (e.g. 'who is X and who is her husband'), answer every part. "
    "Give a clear, informative paragraph or a few sentences—not just one word or one name. "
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


def _answer_via_hf(
    question: str,
    *,
    model_name: str = "Qwen/Qwen2-0.5B-Instruct",
    device: str = "cpu",
    max_new_tokens: int = 512,
    temperature: float = 0.3,
    system: str = DEFAULT_SYSTEM,
) -> str | None:
    """Use Hugging Face transformers (local). Returns None if import or inference fails."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        if device == "cpu":
            model = model.to("cpu")

        # Simple prompt that works with any causal LM (no chat template required)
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
        logger.debug("HF LLM inference failed: %s", e)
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
        self._hf_loaded: bool = False  # avoid loading HF until fallback is needed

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

        logger.info("Ollama unavailable, using Hugging Face fallback model: %s", self.hf_model)
        reply = _answer_via_hf(
            q,
            model_name=self.hf_model,
            device=self.device,
            max_new_tokens=self.hf_max_new_tokens,
            temperature=self.hf_temperature,
        )
        if reply:
            return reply

        return "Sorry, I could not generate an answer. Start Ollama (e.g. ollama run llama3.2) or check that the fallback model can load."
