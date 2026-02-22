# Paper Notes to Design Choices

## 1) Attention Is All You Need
- Use Transformer encoder-decoder architecture for translation and sequence modeling.
- Justifies using NLLB/Transformer family for multilingual MT.

## 2) BERT (Pre-training of Deep Bidirectional Transformers)
- Use bidirectional contextual encoders for question answering.
- Reader module follows BERT-style fine-tuning on QA spans.

## 3) Sentence-BERT
- Use siamese/triplet contrastive objective to build semantic embeddings.
- Retriever module uses sentence embeddings + FAISS nearest-neighbor search.

## 4) Whisper (Robust Speech Recognition via Large-Scale Weak Supervision)
- Use large-scale weakly supervised multilingual ASR.
- ASR module uses Whisper-family checkpoints and can be domain fine-tuned.

