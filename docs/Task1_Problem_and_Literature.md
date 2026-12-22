# Task 1 — Problem Formulation & Literature Review Matrix

**Topic:** Cross-Modal Alignment for Radiology Report Generation from Chest X-Rays
**Dataset:** IU X-Ray (Indiana University Chest X-ray Collection) | **Architecture:** Swin Transformer encoder + DistilGPT-2 decoder

---

## 1. Problem formulation

### 1.1 Research problem
Given the frontal and lateral chest X-ray images of one study, automatically generate the *Findings* section of the radiology report in natural English.
Formally, for a study with images $I = \{I_1, I_2\}$ and report $Y = (y_1, \dots, y_T)$, learn a model $p_\theta(Y \mid I) = \prod_{t=1}^{T} p_\theta(y_t \mid y_{<t}, I)$.

The hard part is the **semantic gap** between pixels and medical language. Image features and word features live in different spaces. The disease-related evidence is a small region of the image and a few words of the report. And most reports in the dataset describe normal studies. A decoder that does not properly link image evidence to words learns to output a generic "normal" template.

### 1.2 Research objectives
1. Build a reproducible IU X-Ray pipeline: image–report pairing, CLAHE preprocessing, text cleaning, and an 80/10/10 study-level split with no leakage.
2. Implement a baseline (ResNet-50 + DistilGPT-2) and the teacher-specified Swin-T + DistilGPT-2 model.
3. Propose a lightweight **duplicate-aware contrastive cross-modal alignment** module that adds an image–report matching objective to training.
4. Evaluate with BLEU-1..4 and ROUGE-1/2/L, test significance with paired tests, run an ablation study, and visualize model behavior with cross-attention maps and Grad-CAM.

### 1.3 Research questions
- **RQ1:** Does a hierarchical Swin Transformer encoder produce better reports than a ResNet-50 encoder when both feed the same GPT-2 decoder?
- **RQ2:** Does adding an explicit contrastive image–report alignment loss improve the generated reports compared with cross-attention alone?
- **RQ3:** How sensitive is the improvement to the alignment weight λ, and does using two views help over a single view?
- **RQ4:** Do the attention and Grad-CAM maps fall on anatomically plausible regions for the generated findings?

### 1.4 Research challenges
- **Small dataset.** 3,337 usable studies after filtering (we measured this from the XML files).
- **Template-heavy text.** Only 2,552 of the 3,337 findings texts are unique (measured), so many studies share exactly the same report.
- **Class imbalance.** About 36% of the studies we use are tagged only as "normal" in their MeSH labels (measured).
- **Anonymization tokens.** "XXXX" appears inside sentences and has to be cleaned out.
- **Weak metrics.** BLEU and ROUGE measure word overlap, not clinical correctness.
- **Limited compute.** A single free T4 GPU.

### 1.5 Research gap
The literature (Section 2) shows that cross-modal alignment clearly helps report generation. However, the recent methods do it by adding substantial machinery:
- memory banks [Tao 2024],
- knowledge dictionaries [Huang 2025],
- topic learning modules [Mei 2025],
- longitudinal prior studies [Liu 2025],
- patient indication text [Miao 2026],
- anatomy-localized observation labels [Wang 2026],
- multi-billion-parameter LLMs [Jayas 2026; Lee 2025; Edirisinghe 2025].

The gap is a **lightweight alignment objective that needs no extra labels, no extra data and no LLM**, studied with the teacher-specified Swin + GPT-2 design on IU X-Ray with a leakage-free 80/10/10 split and paired significance tests.

There is also a dataset-specific issue. Standard InfoNCE treats every other report in a batch as a negative. On IU X-Ray many studies share an identical report, so InfoNCE penalizes matches that are actually correct. We address this with duplicate-aware soft targets.

### 1.6 Proposed methodology (summary)
Swin-T encodes both views into 2 × 49 patch tokens. A linear projection maps them to the decoder width, and a learned view embedding marks which view each token came from. DistilGPT-2 with added cross-attention layers generates the report.

During training, a contrastive head pulls each study's pooled image embedding toward the embedding of its own report. The report embedding comes from a text-only pass through the same decoder. The two objectives are combined as $\mathcal{L} = \mathcal{L}_{CE} + \lambda\,\mathcal{L}_{align}$.

### 1.7 Expected contributions
1. A duplicate-aware contrastive alignment objective for template-heavy report datasets, which adds only two small MLP heads.
2. A controlled comparison (M1 vs M2 vs M3) that separates the effect of the encoder from the effect of the alignment loss, plus an ablation over λ and the number of views.
3. A reproducible, leakage-free 80/10/10 IU X-Ray pipeline with paired bootstrap and Wilcoxon significance tests, and released code.

---

## 2. Literature review matrix (10 core papers, 2024–2026)

How this matrix was built:
- Every paper was verified through its DOI on Crossref on 13 Dec 2026.
- "Method", "Dataset" and "Key results" come **only from the paper's published abstract**. Where an abstract gives no numbers, the cell says so. Read the full text before quoting any additional numbers.
- "Limitations / gap" is **our own analysis** based on the abstract.

| # | Author / Year | Title | Venue / DOI | Proposed method | Dataset(s) | Metrics (per abstract) | Key results (per abstract) | Limitations / gap (our analysis) |
|---|---|---|---|---|---|---|---|---|
| 1 | Tao et al., 2024 | Memory-Based Cross-Modal Semantic Alignment Network for Radiology Report Generation | IEEE JBHI 28(7); 10.1109/jbhi.2024.3393018 | Encoder–decoder with a long-term clinical memory bank, a cross-modal semantic alignment module (SAM), and learnable memory tokens used as prompts | MIMIC-CXR | NLG metrics (not listed in abstract) | State-of-the-art on MIMIC-CXR (no numbers in abstract) | Memory bank and retrieval add complexity; IU X-Ray not mentioned in abstract |
| 2 | Huang et al., 2025 | Knowledge-Guided Cross-Modal Alignment and Progressive Fusion for Chest X-Ray Report Generation (KCAP) | IEEE TMM 27; 10.1109/tmm.2024.3521728 | Medical knowledge dictionary (frequent phrases) used as a bridge for alignment, alignment-fusion module, progressive fusion | IU X-Ray, MIMIC-CXR | Not listed in abstract | "Demonstrates effectiveness" (no numbers in abstract) | Depends on a handcrafted, frequency-based dictionary; extra fusion stages |
| 3 | Mei et al., 2025 | Adaptive Medical Topic Learning for Enhanced Fine-Grained Cross-Modal Alignment in Medical Report Generation | IEEE TMM 27; 10.1109/tmm.2025.3543101 | Global–local contrastive loss to learn medical topics; topic-level and token-level alignment; key-token prediction module | IU X-Ray, MIMIC-CXR | Not listed in abstract | Outperforms state-of-the-art baselines (no numbers in abstract) | Several extra modules; topic count and design add hyper-parameters |
| 4 | Liu et al., 2025 | Enhanced Contrastive Learning with Multi-view Longitudinal Data for Chest X-ray Report Generation (MLRG) | CVPR 2025; 10.1109/cvpr52734.2025.00968 | Multi-view longitudinal contrastive pre-training; tokenized absence encoding for missing prior knowledge | MIMIC-CXR, MIMIC-ABN, Two-view CXR | BLEU-4, F1, F1-RadGraph | +2.3% BLEU-4 (MIMIC-CXR), +5.5% F1 (MIMIC-ABN), +2.7% F1-RadGraph (Two-view CXR) over prior SOTA | Needs longitudinal prior studies (IU X-Ray has none) and a separate pre-training stage |
| 5 | Tsaniya et al., 2025 | Medical Report Generation With Knowledge Distillation and Multi-Stage Hierarchical Attention in Vision Transformer Encoder and GPT-2 Decoder | IEEE Access 13; 10.1109/access.2025.3588344 | ViT encoder distilled from a CNN ensemble (VGG16, InceptionV3, DenseNet121); GPT-2 decoder; multi-stage hierarchical attention | MIMIC-CXR | BLEU, abnormality precision | BLEU 0.127; abnormality precision 0.8832 | Closest to our encoder–GPT-2 design, but no explicit contrastive image–text alignment; needs three teacher CNNs |
| 6 | Edirisinghe et al., 2025 | Chest X-Ray Report Generation Using Abnormality Guided Vision Language Model (META-CXR) | IEEE Access 13; 10.1109/access.2025.3606961 | Multi-encoder backbone (CNN + ViT + Swin), META-Former (modified Q-Former), abnormality classifier whose output is used as soft prompts for an LLM | MIMIC-CXR, CheXpert | F1, BERTScore, METEOR | F1 0.699 (CheXpert abnormality classification); BERTScore 0.426, METEOR 0.173 (MIMIC-CXR) | Heavy: several encoders plus an LLM; high compute |
| 7 | Miao et al., 2026 | Patient-specific multimodal learning with multi-view contrastive alignment for chest X-ray report generation (EVOKE) | Bioinformatics 42(8); 10.1093/bioinformatics/btag566 | Multi-view contrastive learning (view–view and view–report) plus a knowledge-guided generator that uses the patient's indication text | MIMIC-CXR, MIMIC-ABN, Multi-view CXR, Two-view CXR | F1-RadGraph, BLEU-1, BLEU-4, F1-CheXbert | +2.9% F1-RadGraph (MIMIC-CXR), +5.0% BLEU-1 (MIMIC-ABN), +1.5% BLEU-4 (Multi-view CXR), +8.2% F1-CheXbert (Two-view CXR) | Needs extra patient text (indication); not image-only |
| 8 | Jayas et al., 2026 | LlamaRG: A Multi-View Large Language Model for Radiology Report Generation | CVPR Findings 2026; 10.1109/cvprf71909.2026.00552 | Natively multimodal LLaMA-3.2-11B; multi-view input; self-critical sequence training with a hybrid clinical/linguistic reward | MIMIC-CXR | Textual fluency and clinical accuracy (not listed) | Better than compared methods (no numbers in abstract) | 11B parameters; not feasible on a single free GPU |
| 9 | Wang et al., 2026 | Observation-Guided Cross-Modal Enhancement and Alignment for Radiology Report Generation (OCEA) | IEEE SMC 2026; 10.1109/smc63593.2026.11788531 | Observation-guided enhancement, adaptive relevance fusion gate, multi-label contrastive loss plus global image–report contrastive loss | IU X-Ray, MIMIC-CXR | Multiple criteria (not listed) | Competitive or superior (no numbers in abstract) | Needs anatomy-localized observation labels; explicitly names normal-sample bias as an open problem |
| 10 | Lee et al., 2025 | CXR-LLaVA: a multimodal large language model for interpreting chest X-ray images | European Radiology 35(7); 10.1007/s00330-024-11339-6 | ViT pre-trained on 374,881 labeled CXRs, combined with a LLaVA-style LLM and fine-tuned on 217,699 reports | MIMIC (internal) + external test set | F1, radiologist acceptability | Mean F1 0.81 (internal) and 0.56 (external) on six findings; 72.7% acceptable for autonomous reporting vs 84.0% for ground truth | Needs very large data and compute; large drop on external data |

### Further verified 2024–2026 papers (cited in the paper; full text/abstract not reviewed)
These were verified by DOI. We cite them **only** for what their titles state, i.e. that the approach exists:

| Paper | What the title tells us |
|---|---|
| Hou et al., 2025, *ESWA* 269, 10.1016/j.eswa.2025.126394 | Recalibrated cross-modal alignment with weakly supervised contrastive learning |
| Liu et al., 2026, *AAAI* 40(9), 10.1609/aaai.v40i9.37657 (PriorRG) | Prior-guided contrastive pre-training |
| Shahzadi et al., 2024, *J. Imaging Inform. Med.* 37(6), 10.1007/s10278-024-01126-6 (CSAMDT) | Memory-driven transformer |
| Zhu et al., 2025, *J. Imaging Inform. Med.* 38(5), 10.1007/s10278-025-01422-9 | Multi-level cross-attention with contrastive learning |
| Tang et al., 2026, *EAAI* 181, 10.1016/j.engappai.2026.115620 | Orthogonal adaptive contrastive learning |
| Xu et al., 2026, *Applied Soft Computing* 201, 10.1016/j.asoc.2026.115731 | Swin Transformer + ClinicalBERT with gated fusion |
| Zhao et al., 2026, *ICASSP*, 10.1109/icassp55912.2026.11460414 (MP-CXR) | Image–label alignment |
| Hou et al., 2026, *Information Fusion* 136, 10.1016/j.inffus.2026.104576 | Collaborative cross-modal fusion |
| Liang et al., 2026, *Multimedia Systems* 32(4), 10.1007/s00530-026-02337-3 (AAMN) | Association alignment matrix |

---

## 3. Introduction & Related Work (≈1 page)

### Introduction
Chest radiography is the most frequently performed imaging examination, and writing a free-text report for every study takes a large share of radiologists' time [Demner-Fushman 2016; Johnson 2019]. Automatic radiology report generation aims to produce a draft *Findings* paragraph directly from the images. It extends image captioning [Vinyals 2015] in three ways that make it harder:
- reports are long and structured;
- clinically important evidence occupies a small part of the image and a few words of the text;
- normal studies dominate the data, so models drift toward generic templates [Jing 2018; Chen 2020].

At its core this is a **cross-modal** problem. A visual encoder and a language decoder must map image regions and medical phrases into a shared space where they correspond.

Recent work shows that aligning the two modalities explicitly improves report quality. The approaches include:
- memory-based semantic alignment [Tao 2024];
- knowledge-guided or topic-guided alignment [Huang 2025; Mei 2025];
- contrastive pre-training with multi-view or longitudinal data [Liu 2025; Miao 2026];
- large multimodal language models [Lee 2025; Jayas 2026].

These gains come at a cost. The methods need extra memory banks, handcrafted knowledge, auxiliary labels, prior studies, patient context, or billions of parameters, which puts them out of reach of small datasets and low-compute settings.

In this project we study a lightweight alternative built from the teacher-specified Swin Transformer encoder [Liu 2021] and a small GPT-2 decoder [Radford 2019]. We add one contrastive alignment objective [Radford 2021] that pulls each study's image embedding toward its own report's embedding. Because IU X-Ray contains many identical template reports, we make the objective **duplicate-aware**, so that two studies with the same report are never pushed apart.

### Related Work
**Report generation.** Early systems combined CNN encoders with recurrent decoders and co-attention [Jing 2018]. Transformer decoders with memory, such as R2Gen [Chen 2020] and its cross-modal memory successor CMN [Chen 2021], became the standard benchmark on IU X-Ray and MIMIC-CXR. Later methods injected prior knowledge [Liu 2021 PPKED; Huang 2023 KiUT], localized anatomical regions [Tanida 2023], or used graph-enhanced contrastive learning [Li 2023].

**Cross-modal alignment.** Alignment-centred methods now dominate the 2024–2026 literature:
- MCSAM [Tao 2024] aligns retrieved memories across modalities.
- KCAP [Huang 2025] uses a medical dictionary as an anchor.
- Mei et al. [2025] align images and text at the topic and token level.
- OCEA [Wang 2026] combines a multi-label contrastive loss with a global contrastive loss.
- Recalibrated alignment with weak contrastive supervision [Hou 2025], orthogonal adaptive contrastive learning [Tang 2026], association alignment matrices [Liang 2026] and collaborative fusion [Hou 2026] show the variety of designs.
- Contrastive pre-training on multi-view and longitudinal data gives further gains on MIMIC-CXR [Liu 2025; Miao 2026; Liu 2026 PriorRG].

**Encoders and decoders.** Swin-based encoders have been combined with BERT-type text models [Xu 2026] and with multi-encoder fusion [Edirisinghe 2025]. GPT-2 decoders have been paired with distilled ViT encoders [Tsaniya 2025]. Large multimodal LLMs report strong clinical accuracy but need very large data and compute [Lee 2025; Jayas 2026].

**Gap addressed.** No reviewed work studies a duplicate-aware contrastive objective that is label-free and lightweight, inside a Swin + GPT-2 pipeline trained only on IU X-Ray, with a leakage-free split and paired significance tests. That is the scope of this project.
