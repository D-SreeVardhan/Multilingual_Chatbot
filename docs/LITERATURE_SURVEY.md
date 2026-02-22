# Literature Survey: NLP Voice Doubt Solver (Indian Languages)

This document provides a literature survey of **18 IEEE and other well-reputed papers** relevant to the NLP Voice Doubt Solver pipeline: multilingual automatic speech recognition (ASR), machine translation (MT), question answering (QA), text-to-speech (TTS), language identification, and spoken question answering. Full citations and links are given in IEEE-style where applicable.

---

## 1. Foundation: Transformers and Language Models

### [1] Attention Is All You Need
**Authors:** A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin.  
**Title:** Attention is all you need.  
**Venue:** In *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.  
**Links:**  
- arXiv: https://arxiv.org/abs/1706.03762  
- PDF: https://arxiv.org/pdf/1706.03762  

### [2] BERT: Pre-training for Language Understanding
**Authors:** J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova.  
**Title:** BERT: Pre-training of deep bidirectional transformers for language understanding.  
**Venue:** In *Proc. NAACL-HLT*, Minneapolis, MN, USA, 2019, pp. 4171–4186.  
**Links:**  
- ACL Anthology: https://aclanthology.org/N19-1423/  
- arXiv: https://arxiv.org/abs/1810.04805  

### [3] RoBERTa: Robustly Optimized BERT
**Authors:** Y. Liu, M. Ott, N. Goyal, J. Du, M. Joshi, D. Chen, O. Levy, M. Lewis, L. Zettlemoyer, and V. Stoyanov.  
**Title:** RoBERTa: A robustly optimized BERT pretraining approach.  
**Venue:** arXiv preprint arXiv:1907.11692, 2019.  
**Links:**  
- arXiv: https://arxiv.org/abs/1907.11692  

---

## 2. Automatic Speech Recognition (ASR)

### [4] Whisper: Large-Scale Weakly Supervised ASR
**Authors:** A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever.  
**Title:** Robust speech recognition via large-scale weak supervision.  
**Venue:** OpenAI technical report; also arXiv:2212.04356, 2022.  
**Links:**  
- arXiv: https://arxiv.org/abs/2212.04356  
- OpenAI: https://openai.com/research/whisper  

### [5] wav2vec 2.0: Self-Supervised Speech Representations
**Authors:** A. Baevski, Y. Zhou, A. Mohamed, and M. Auli.  
**Title:** wav2vec 2.0: A framework for self-supervised learning of speech representations.  
**Venue:** In *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 12449–12460.  
**Links:**  
- arXiv: https://arxiv.org/abs/2006.11477  
- NeurIPS: https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html  

### [6] Unified ASR for South Indian Languages (IEEE)
**Authors:** C. S. Anoop and A. G. Ramakrishnan.  
**Title:** Exploring a unified ASR for multiple South Indian languages leveraging multilingual acoustic and language models.  
**Venue:** In *Proc. IEEE Spoken Language Technology Workshop (SLT)*, Doha, Qatar, Jan. 2023, pp. 1092–1098.  
**DOI:** 10.1109/SLT54892.2023.10022380  
**Links:**  
- IEEE Xplore: https://ieeexplore.ieee.org/document/10022380  

### [7] Common Voice: Multilingual Speech Corpus
**Authors:** R. Ardila, M. Branson, K. Davis, M. Henretty, M. Kohler, J. Meyer, R. Morais, L. Saunders, F. M. Tyers, and G. Weber.  
**Title:** Common voice: A massively-multilingual speech corpus.  
**Venue:** In *Proc. 12th Language Resources and Evaluation Conference (LREC)*, Marseille, France, 2020, pp. 4218–4222.  
**Links:**  
- ACL Anthology: https://aclanthology.org/2020.lrec-1.520/  

---

## 3. Machine Translation (MT)

### [8] No Language Left Behind (NLLB)
**Authors:** NLLB Team, M. R. Costa-jussà, J. Cross, O. Çelebi, M. Elbayad, K. Heafield, K. Heffernan, E. Kalbassi, J. Lam, D. Licht, J. Maillard, A. Sun, S. Wang, G. Wenzek, A. Youngblood, et al.  
**Title:** No language left behind: Scaling human-centered machine translation.  
**Venue:** arXiv preprint arXiv:2207.04672, 2022; extended in *Nature*, vol. 630, pp. 841–846, 2024.  
**Links:**  
- arXiv: https://arxiv.org/abs/2207.04672  
- Meta Research: https://ai.meta.com/research/no-language-left-behind  

---

## 4. Question Answering (QA) and Retrieval

### [9] SQuAD: Stanford Question Answering Dataset
**Authors:** P. Rajpurkar, J. Zhang, K. Lopyrev, and P. Liang.  
**Title:** SQuAD: 100,000+ questions for machine comprehension of text.  
**Venue:** In *Proc. EMNLP*, Austin, TX, USA, 2016, pp. 2383–2392.  
**Links:**  
- ACL Anthology: https://aclanthology.org/D16-1264/  
- arXiv: https://arxiv.org/abs/1606.05250  

### [10] SQuAD 2.0: Unanswerable Questions
**Authors:** P. Rajpurkar, R. Jia, and P. Liang.  
**Title:** Know what you don’t know: Unanswerable questions for SQuAD.  
**Venue:** In *Proc. ACL*, Melbourne, Australia, 2018, pp. 784–789.  
**Links:**  
- ACL Anthology: https://aclanthology.org/P18-2124/  
- Dataset: https://rajpurkar.github.io/SQuAD-explorer/  

### [11] TyDi QA: Multilingual QA Benchmark
**Authors:** J. H. Clark, E. Choi, M. Collins, D. Garrette, T. Kwiatkowski, V. Nikolaev, and J. Palomaki.  
**Title:** TyDi QA: A benchmark for information-seeking question answering in typologically diverse languages.  
**Venue:** *Trans. Assoc. Comput. Linguist.*, vol. 8, pp. 454–470, 2020.  
**DOI:** 10.1162/tacl_a_00317  
**Links:**  
- ACL Anthology: https://aclanthology.org/2020.tacl-1.30/  
- Google Research: https://github.com/google-research-datasets/tydiqa  

### [12] Sentence-BERT: Sentence Embeddings
**Authors:** N. Reimers and I. Gurevych.  
**Title:** Sentence-BERT: Sentence embeddings using Siamese BERT-networks.  
**Venue:** In *Proc. EMNLP-IJCNLP*, Hong Kong, 2019, pp. 3982–3992.  
**Links:**  
- ACL Anthology: https://aclanthology.org/D19-1410/  
- arXiv: https://arxiv.org/abs/1908.10084  

### [13] Dense Passage Retriever (DPR)
**Authors:** V. Karpukhin, B. Oğuz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, and W. Yih.  
**Title:** Dense passage retrieval for open-domain question answering.  
**Venue:** In *Proc. EMNLP*, 2020, pp. 6769–6781.  
**Links:**  
- arXiv: https://arxiv.org/abs/2004.04906  
- ACL Anthology: https://aclanthology.org/2020.emnlp-main.550/  

### [14] FAISS: Billion-Scale Similarity Search (IEEE)
**Authors:** J. Johnson, M. Douze, and H. Jégou.  
**Title:** Billion-scale similarity search with GPUs.  
**Venue:** *IEEE Trans. Big Data*, vol. 7, no. 3, pp. 535–547, Sep. 2021.  
**DOI:** 10.1109/TBDATA.2019.2921572  
**Links:**  
- IEEE Xplore: https://ieeexplore.ieee.org/document/8733051  
- arXiv: https://arxiv.org/abs/1702.08734  

---

## 5. Spoken Question Answering (SQA)

### [15] Improving Spoken QA with Contextualized Representations (IEEE)
**Authors:** D. Su and P. Fung.  
**Title:** Improving spoken question answering using contextualized word representation.  
**Venue:** In *Proc. IEEE Int. Conf. Acoust., Speech, Signal Process. (ICASSP)*, Barcelona, Spain, 2020, pp. 7989–7993.  
**DOI:** 10.1109/ICASSP40776.2020.9053979  
**Links:**  
- IEEE Xplore: https://ieeexplore.ieee.org/document/9053979  

### [16] Uncertainty-Aware Representations for Spoken QA (IEEE)
**Authors:** M. Unlu and E. Arisoy.  
**Title:** Uncertainty-aware representations for spoken question answering.  
**Venue:** In *Proc. IEEE Spoken Language Technology Workshop (SLT)*, 2021, pp. 880–886.  
**DOI:** 10.1109/SLT48900.2021.9383547  
**Links:**  
- IEEE Xplore: https://ieeexplore.ieee.org/document/9383547  

---

## 6. Text-to-Speech and Multilingual Speech

### [17] MMS: Scaling Speech Technology to 1,000+ Languages
**Authors:** V. Pratap, A. Tjandra, B. Shi, P. Tomasello, A. Babu, S. Kundu, A. Elkahky, Z. Ni, A. Vyas, M. Fazel-Zarandi, A. Baevski, Y. Adi, X. Zhang, W.-N. Hsu, A. Conneau, and M. Auli.  
**Title:** Scaling speech technology to 1,000+ languages.  
**Venue:** *J. Mach. Learn. Res.*, vol. 25, no. 78, pp. 1–75, 2024; earlier arXiv:2305.13516, 2023.  
**Links:**  
- arXiv: https://arxiv.org/abs/2305.13516  
- JMLR: https://jmlr.org/papers/v25/23-1318.html  
- Meta Research: https://research.facebook.com/publications/scaling-speech-technology-to-1000-languages  

---

## 7. Language Identification and Text Classification

### [18] fastText: Efficient Text Classification
**Authors:** A. Joulin, E. Grave, P. Bojanowski, and T. Mikolov.  
**Title:** Bag of tricks for efficient text classification.  
**Venue:** In *Proc. 15th Conf. Eur. Chapter Assoc. Comput. Linguist. (EACL)*, Valencia, Spain, 2017, vol. 2 (Short Papers), pp. 427–431.  
**Links:**  
- ACL Anthology: https://aclanthology.org/E17-2068/  
- fastText (language ID): https://fasttext.cc/docs/en/language-identification.html  

---

## Summary Table

| # | Topic        | Paper (short)                    | Venue / Type        |
|---|--------------|----------------------------------|----------------------|
| 1 | Transformers | Attention is all you need        | NeurIPS 2017         |
| 2 | LM           | BERT                             | NAACL 2019           |
| 3 | LM           | RoBERTa                          | arXiv 2019           |
| 4 | ASR          | Whisper                          | OpenAI / arXiv 2022  |
| 5 | ASR          | wav2vec 2.0                      | NeurIPS 2020         |
| 6 | ASR          | Unified ASR South Indian (IEEE)  | IEEE SLT 2023        |
| 7 | Data         | Common Voice                     | LREC 2020            |
| 8 | MT           | NLLB                             | arXiv / Nature 2022+ |
| 9 | QA           | SQuAD                            | EMNLP 2016           |
|10 | QA           | SQuAD 2.0                        | ACL 2018             |
|11 | QA           | TyDi QA                          | TACL 2020            |
|12 | Retrieval    | Sentence-BERT                    | EMNLP 2019           |
|13 | Retrieval    | Dense Passage Retriever           | EMNLP 2020           |
|14 | Retrieval    | FAISS (IEEE)                     | IEEE Trans. Big Data |
|15 | SQA          | Contextualized SQA (IEEE)        | IEEE ICASSP 2020     |
|16 | SQA          | Uncertainty-aware SQA (IEEE)      | IEEE SLT 2021       |
|17 | TTS/Speech   | MMS (1,000+ languages)           | JMLR 2024            |
|18 | Lang ID      | fastText                         | EACL 2017            |

---

## Relevance to This Project

- **ASR:** [1], [4], [5], [6], [7] — Transformer/Whisper/wav2vec, Indian-language ASR, Common Voice.  
- **MT:** [1], [8] — NLLB and FLORES-style codes for Hindi, Tamil, Telugu, Kannada, English.  
- **QA:** [2], [3], [9], [10], [11], [12], [13], [14] — BERT/RoBERTa, SQuAD/TyDi, retrieval (Sentence-BERT, DPR, FAISS).  
- **SQA:** [15], [16] — Spoken QA and robustness to ASR errors.  
- **TTS:** [17] — MMS-TTS for Indic and multilingual synthesis.  
- **Language ID:** [18] — fastText `lid.176.bin` for pipeline language detection.

All links were valid at the time of writing. For IEEE papers, use the DOI or IEEE Xplore URL for stable access.
