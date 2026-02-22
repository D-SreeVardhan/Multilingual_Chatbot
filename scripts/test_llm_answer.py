#!/usr/bin/env python3
"""Quick test that the LLM gives a sensible answer (no obvious hallucination like Tom Hanks/Joe Biden)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.answer import OpenDomainLLM
from src.utils.config import load_yaml


def main():
    c = load_yaml(ROOT / "configs/llm.yaml")
    llm = OpenDomainLLM(
        ollama_url=c["ollama_url"],
        ollama_model=c["ollama_model"],
        ollama_timeout_seconds=5,
        hf_fallback_model=c["hf_fallback_model"],
        hf_max_new_tokens=256,
        hf_temperature=c.get("hf_temperature", 0.1),
        device="cpu",
    )
    question = "Who were the members of Guns N' Roses?"
    print("Question:", question)
    print()
    ans = llm.answer(question)
    print("Answer:")
    print(ans)
    print()
    bad = ("Tom Hanks" in ans or "tom hanks" in ans.lower() or
           "Joe Biden" in ans or "joe biden" in ans.lower())
    good = "axl" in ans.lower() or "slash" in ans.lower()
    print("Contains hallucination (Tom Hanks/Joe Biden):", bad)
    print("Mentions real members (Axl/Slash):", good)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
