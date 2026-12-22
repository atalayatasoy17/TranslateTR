# Model Selection

## 1. Objective

Select a pre-trained English-to-Turkish translation model
for domain-specific fine-tuning in TranslateTR.

## 2. Selection Criteria

- Semantic accuracy
- Turkish fluency
- Technical terminology preservation
- Context awareness
- Inference latency
- Memory requirements
- Fine-tuning feasibility
- Local inference support

## 3. Evaluated Models

| Model | Parameters | Precision | Decoding |
|---|---:|---|---|
| OPUS-MT | 236.88M | FP16 | Beam 5 |
| NLLB-200 Distilled | 615.07M | FP16 | Beam 5 |
| TranslateGemma 4B | 4.30B | BF16 | Greedy |

## 4. Experimental Environment

- Hardware: Apple M5 Pro
- Unified Memory: 24 GB
- Backend: PyTorch MPS
- Python: 3.12.16
- PyTorch: 2.16.0
- Transformers: 5.27.1

## 5. Benchmark Methodology

- 10 English evaluation samples
- 5 measured runs per sample
- 50 measured translations per model
- Batch size of 1

The evaluation samples cover technical terminology,
fluency, context awareness, modality, negation,
numerical accuracy, academic writing, general English,
and software engineering.

## 6. Performance Results

| Metric | OPUS-MT | NLLB-200 | TranslateGemma |
|---|---:|---:|---:|
| Mean Latency (ms) | 62.33 | 182.57 | 830.86 |
| Median Latency (ms) | 56.68 | 168.91 | 764.66 |
| P95 Latency (ms) | 110.20 | 294.02 | 1345.27 |
| Tokens/sec | 237.46 | 110.64 | 26.36 |
| Translations/sec | 16.04 | 5.48 | 1.20 |
| Parameter Memory (MiB) | 451.82 | 1173.16 | 8201.75 |

## 7. Qualitative Observations

### OPUS-MT

- Lowest measured inference latency.
- Smallest parameter memory footprint.
- Promising semantic preservation.
- Inconsistent technical terminology translation.
- Occasionally unnatural Turkish expressions.

### NLLB-200

- Higher inference latency than OPUS-MT.
- Inaccurate translations of some technical concepts.
- Inconsistent contextual interpretation.
- Percentage formatting issues in Turkish.

### TranslateGemma 4B

- Partial preservation of English technical terminology.
- Highest parameter memory requirements.
- Highest measured inference latency.
- Semantic deviations in several evaluation samples.
- Occasional grammatical errors.

## 8. Selected Model

**Helsinki-NLP/opus-mt-tc-big-en-tr**

OPUS-MT has been selected as the initial fine-tuning
candidate for TranslateTR.

The decision is based on its inference efficiency,
parameter memory requirements, preliminary translation
quality, and feasibility of local experimentation.

## 9. Limitations

The initial evaluation contains only 10 unique samples.

The models use different tokenizers, numerical
precisions, and decoding strategies.

Generated token throughput is therefore not directly
comparable across models.

The current findings are preliminary. A larger,
independent evaluation dataset is required to assess
translation quality before and after fine-tuning.

## 10. Fine-Tuning Objectives

- Improve technical terminology preservation.
- Improve Turkish fluency and grammatical accuracy.
- Preserve semantic meaning and contextual relationships.
- Preserve numerical values, negation, and modality.
- Maintain general-domain translation capabilities.
- Minimize hallucinations and omissions.

## 11. Experiment Artifacts

- [OPUS-MT](../experiments/01_opus_mt/)
- [NLLB-200](../experiments/02_nllb/)
- [TranslateGemma](../experiments/03_translategemma/)