from __future__ import annotations


class Translator:
    """Single-direction translator (one model per direction)."""

    def __init__(self, model_name: str, src_lang: str, tgt_lang: str, device: str = "cpu") -> None:
        self.tokenizer = None
        self.model = None
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        except Exception:
            self.tokenizer = None
            self.model = None
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.device = device

    def translate(self, text: str, src_lang: str | None = None, tgt_lang: str | None = None) -> str:
        if self.tokenizer is None or self.model is None:
            return text
        source = src_lang or self.src_lang
        target = tgt_lang or self.tgt_lang
        self.tokenizer.src_lang = source
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(target)
        generated = self.model.generate(
            **encoded,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=512,
            repetition_penalty=1.2,
            length_penalty=0.6,
            no_repeat_ngram_size=4,
            early_stopping=True,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


class BilingualMT:
    """Single NLLB model for translating to English and from English to a target language."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.tokenizer = None
        self.model = None
        self.device = device
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        except Exception:
            self.tokenizer = None
            self.model = None

    def to_english(self, text: str, src_lang: str) -> str:
        if self.tokenizer is None or self.model is None:
            return text
        self.tokenizer.src_lang = src_lang
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        generated = self.model.generate(
            **encoded,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=512,
            repetition_penalty=1.2,
            length_penalty=0.6,
            no_repeat_ngram_size=4,
            early_stopping=True,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def from_english(self, text: str, tgt_lang: str) -> str:
        if self.tokenizer is None or self.model is None:
            return text
        self.tokenizer.src_lang = "eng_Latn"
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        generated = self.model.generate(
            **encoded,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=512,
            repetition_penalty=1.2,
            length_penalty=0.6,
            no_repeat_ngram_size=4,
            early_stopping=True,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
