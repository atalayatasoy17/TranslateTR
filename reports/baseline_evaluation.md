# TranslateTR — Baseline Evaluation Report

| Attribute | Value |
|---|---|
| Project | TranslateTR |
| Report Version | 1.0.0 |
| Translation Direction | English → Turkish |
| Selected Model | Helsinki-NLP/opus-mt-tc-big-en-tr |
| Evaluation Stage | Pre-Fine-Tuning |
| Status | Completed |
| Date | 2026-12-22 |

---

## 1. Executive Summary

TranslateTR is an English-to-Turkish neural machine translation
project focused on producing accurate, fluent and context-aware
translations while preserving selected English technical terms.

Three pretrained translation models were evaluated to identify
a suitable foundation for domain-specific fine-tuning.

OPUS-MT was selected based on its inference efficiency,
resource requirements and observed translation quality.

The baseline evaluation revealed significant limitations in
technical terminology preservation, mathematical symbol
retention and Markdown formatting.

These findings establish the primary objectives for subsequent
fine-tuning and translation pipeline development.

### Key Results

| Metric | Baseline |
|---|---:|
| BLEU | 32.8157 |
| chrF | 64.5048 |
| chrF++ | 60.9288 |
| COMET | 0.9000 |
| Terminology Preservation | 6.90% |
| Numerical Preservation | 100.00% |
| Mathematical Symbol Preservation | 25.00% |
| Strict Code Preservation | 0.00% |
| Code Content Preservation | 100.00% |

Quality and preservation metrics are reported on the
TranslateTR Custom Development Dataset.

---

## 2. Project Objectives

The primary objective is to develop a translation system
that produces natural Turkish text while respecting
domain-specific terminology requirements.

### Translation Requirements

- Preserve semantic meaning.
- Produce fluent and grammatically correct Turkish.
- Preserve selected English technical terminology.
- Maintain numerical accuracy.
- Preserve mathematical expressions and operators.
- Protect source code and Markdown formatting.
- Maintain contextual consistency.
- Support efficient local inference.

### Target Domains

- Machine Learning
- Software Engineering
- Data Science
- Academic Writing
- General English

### Example

**Source**

> The neural network uses dropout to reduce overfitting.

**Baseline OPUS-MT**

> Sinir ağı, fazla takılmayı azaltmak için bırakma kullanır.

**Desired Translation**

> Sinir ağı, overfitting sorununu azaltmak için dropout kullanır.

The desired translation follows the terminology policy
defined in the project glossary.

---

## 3. Experimental Environment

### Hardware and Runtime

| Component | Configuration |
|---|---|
| Platform | macOS |
| Architecture | Apple Silicon |
| Acceleration Backend | Metal Performance Shaders (MPS) |
| Python | 3.12.16 |
| PyTorch | 2.16.0 |
| Transformers | 5.27.1 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| SacreBLEU | 2.6.0 |
| Package Manager | uv |
| Random Seed | 42 |

### COMET Evaluation Environment

COMET evaluation was performed in an isolated Python
environment to accommodate dependency compatibility
requirements.

| Component | Version |
|---|---|
| Unbabel COMET | 2.2.7 |
| PyTorch | 2.16.0 |
| Transformers | 4.57.6 |
| NumPy | 1.26.4 |
| Pandas | 3.0.6 |
| Device | CPU |
| Precision | FP32 |

Dependencies are recorded in:

- `pyproject.toml`
- `uv.lock`
- `requirements-comet.txt`

---

## 4. Baseline Model Comparison

Three pretrained models were evaluated using a common
set of 10 English sentences covering multiple translation
challenges.

Each sentence was translated five times during the
inference benchmark, producing 50 measurements per model.

### 4.1 Evaluated Models

| Model | Parameters | Decoding |
|---|---:|---|
| OPUS-MT | 236.88M | Beam Search (5) |
| NLLB-200 Distilled | 615.07M | Beam Search (5) |
| TranslateGemma | 4.30B | Greedy |

### 4.2 Inference Performance

| Metric | OPUS-MT | NLLB-200 | TranslateGemma |
|---|---:|---:|---:|
| Mean Latency (ms) | 62.33 | 182.57 | 830.86 |
| Median Latency (ms) | 56.68 | 168.91 | 764.66 |
| P95 Latency (ms) | 110.20 | 294.02 | 1345.27 |
| Minimum Latency (ms) | 39.38 | 116.61 | 441.22 |
| Maximum Latency (ms) | 123.91 | 326.26 | 1364.87 |
| Tokens per Second | 237.46 | 110.64 | 26.36 |
| Translations per Second | 16.04 | 5.48 | 1.20 |
| Characters per Second | 1188.92 | 405.87 | 89.18 |

OPUS-MT achieved approximately:

- 2.93× the translation throughput of NLLB-200.
- 13.37× the translation throughput of TranslateGemma.

The models use different tokenizers and decoding strategies.
Token throughput should therefore be interpreted alongside
translation latency and character throughput.

### 4.3 Qualitative Observations

#### OPUS-MT

- Lowest measured inference latency.
- Competitive translation quality on the initial examples.
- Frequent translation of protected English terminology.
- Occasional literal or unnatural technical translations.

#### NLLB-200

- Multilingual translation capabilities.
- Higher inference latency.
- Inconsistent technical terminology handling.
- Occasional unnatural Turkish expressions.

#### TranslateGemma

- Strong translation quality on several technical examples.
- Higher computational and memory requirements.
- Occasional semantic deviations.
- Highest measured inference latency.

The initial qualitative comparison was exploratory and
covered a limited number of examples.

---

## 5. Model Selection

### Selected Model

`Helsinki-NLP/opus-mt-tc-big-en-tr`

OPUS-MT was selected as the primary fine-tuning candidate.

### Selection Criteria

1. Efficient local inference.
2. Relatively low computational requirements.
3. Dedicated English-to-Turkish translation architecture.
4. Competitive qualitative baseline performance.
5. Suitability for iterative domain adaptation experiments.

### Default Inference Configuration

```yaml
model:
  name: Helsinki-NLP/opus-mt-tc-big-en-tr
  device: auto

inference:
  max_new_tokens: 512
  num_beams: 5
  batch_size: 1
```

The model selection decision may be revisited if subsequent
fine-tuning experiments fail to achieve the required
translation quality.

Further details are available in
[Model Selection](../docs/model_selection.md).

---

## 6. Evaluation Datasets

Two complementary development datasets were used to
evaluate general translation quality and project-specific
translation requirements.

### 6.1 FLORES+ Development Dataset

| Property | Value |
|---|---|
| Dataset | openlanguagedata/flores_plus |
| Source Language | eng_Latn |
| Target Language | tur_Latn |
| Split | dev |
| Sentence Pairs | 997 |
| Quick Evaluation Subset | 50 |

The quick evaluation subset is sampled from the development
split using stratified domain sampling.

#### Domain Distribution

| Domain | Samples | Percentage |
|---|---:|---:|
| Wikinews | 348 | 34.90% |
| Wikivoyage | 348 | 34.90% |
| Wikibooks | 301 | 30.19% |
| Total | 997 | 100.00% |

#### Data Integrity

- 997 aligned sentence pairs.
- No missing sentence IDs.
- No duplicate sentence IDs.
- No missing or empty translations.
- Matching source and target ID sets.

The original FLORES+ data is maintained locally and
excluded from version control.

### 6.2 TranslateTR Custom Development Dataset

| Property | Value |
|---|---|
| Version | 1.0.0 |
| Origin | Custom, AI-assisted |
| Sentence Pairs | 50 |
| Categories | 5 |
| Difficulty Levels | 3 |

The custom dataset was developed to evaluate translation
requirements specific to TranslateTR.

#### Category Distribution

| Category | Samples | Percentage |
|---|---:|---:|
| Machine Learning | 15 | 30% |
| Software Engineering | 10 | 20% |
| Data Science | 10 | 20% |
| Academic | 10 | 20% |
| General | 5 | 10% |

#### Difficulty Distribution

| Difficulty | Samples | Percentage |
|---|---:|---:|
| Easy | 10 | 20% |
| Medium | 25 | 50% |
| Hard | 15 | 30% |

### 6.3 Evaluation Data Separation

The development datasets are reserved for evaluation
and model development decisions.

They must be excluded from fine-tuning data.

The FLORES+ devtest split containing 1,012 sentence pairs
is reserved for final evaluation.

An independent custom test dataset will also be prepared
to assess domain-specific generalization.

---

## 7. Tokenization Analysis

The selected MarianTokenizer was analyzed using the
FLORES+ development dataset.

### 7.1 Tokenizer Configuration

| Property | Value |
|---|---|
| Tokenizer | MarianTokenizer |
| Vocabulary Size | 57,060 |
| Maximum Sequence Length | 512 |
| Unknown Token ID | 52,508 |
| Padding Token ID | 57,059 |
| EOS Token ID | 43,741 |

### 7.2 Tokenization Statistics

| Metric | English | Turkish |
|---|---:|---:|
| Total Sentences | 997 | 997 |
| Total Words | 20,954 | 16,692 |
| Total Tokens | 26,210 | 25,239 |
| Mean Tokens | 26.29 | 25.31 |
| Median Tokens | 25 | 24 |
| P95 Tokens | 42 | 42 |
| Maximum Tokens | 73 | 77 |
| Tokens per Word | 1.2508 | 1.5120 |
| Unknown Tokens | 22 | 12 |
| Unknown Token Rate | 0.0839% | 0.0475% |

Turkish exhibited higher token fertility, consistent with
its agglutinative morphology.

### 7.3 Sequence Length Coverage

| Maximum Length | Pair Coverage | Truncated Pairs |
|---|---:|---:|
| 32 | 70.612% | 293 |
| 48 | 97.292% | 27 |
| 64 | 99.599% | 4 |
| 80 | 100.000% | 0 |
| 128 | 100.000% | 0 |
| 256 | 100.000% | 0 |
| 512 | 100.000% | 0 |

Sequence length coverage includes special tokens.

Training sequence length will be selected after analyzing
the actual training corpus.

### 7.4 Special Character Limitations

Several mathematical and scientific symbols produced
unknown tokens during tokenizer analysis.

Examples include:

- α, β, λ
- ≤, ≥, ±
- ∑, ×, →
- €, −, —

These limitations motivate additional preprocessing
experiments for technical content.

---

## 8. Translation Quality Evaluation

### 8.1 Evaluation Metrics

Four complementary translation quality metrics were used.

| Metric | Evaluation Focus |
|---|---|
| BLEU | Word-level n-gram overlap |
| chrF | Character-level n-gram similarity |
| chrF++ | Character and word n-gram similarity |
| COMET | Learned translation quality estimation |

Reference-based COMET evaluation used:

`Unbabel/wmt22-comet-da`

### 8.2 Overall Results

| Dataset | Samples | BLEU | chrF | chrF++ | COMET |
|---|---:|---:|---:|---:|---:|
| TranslateTR Custom | 50 | 32.8157 | 64.5048 | 60.9288 | 0.9000 |
| FLORES+ Dev | 997 | 32.2026 | 64.0521 | 60.6098 | 0.8902 |

BLEU, chrF and chrF++ are corpus-level scores.

COMET scores represent mean segment-level model predictions
and should not be interpreted as percentages of correct
translations.

### 8.3 Performance by Category

| Category | BLEU | chrF | chrF++ | COMET |
|---|---:|---:|---:|---:|
| Academic | 41.489 | 73.662 | 69.714 | 0.9692 |
| Software Engineering | 37.514 | 69.262 | 65.445 | 0.9015 |
| General | 34.587 | 66.568 | 63.499 | 0.9171 |
| Machine Learning | 29.316 | 59.729 | 56.752 | 0.8553 |
| Data Science | 22.549 | 55.965 | 52.262 | 0.8880 |

Academic translations achieved the highest observed scores.

Machine learning and data science translations showed
substantial opportunities for improvement.

Category-level conclusions remain exploratory due to
the limited sample sizes.

### 8.4 Performance by Difficulty

| Difficulty | BLEU | chrF | chrF++ | COMET |
|---|---:|---:|---:|---:|
| Easy | 45.363 | 66.389 | 65.081 | 0.8722 |
| Medium | 35.694 | 66.892 | 63.353 | 0.9212 |
| Hard | 28.034 | 61.894 | 57.799 | 0.8832 |

### 8.5 Metric Correlation

Pearson correlations were calculated using sentence-level
scores from the custom development dataset.

| Metric | BLEU | chrF | chrF++ | COMET |
|---|---:|---:|---:|---:|
| BLEU | 1.000 | 0.814 | 0.874 | 0.384 |
| chrF | 0.814 | 1.000 | 0.986 | 0.557 |
| chrF++ | 0.874 | 0.986 | 1.000 | 0.520 |
| COMET | 0.384 | 0.557 | 0.520 | 1.000 |

COMET exhibited lower correlation with lexical metrics
than the lexical metrics exhibited with one another.

### 8.6 FLORES+ Inference Performance

| Metric | Value |
|---|---:|
| Samples | 997 |
| Total Translation Time | 102.31 s |
| Average Latency | 102.62 ms |
| Translations per Second | 9.74 |
| Empty Predictions | 0 |

Differences from the initial inference benchmark reflect
the different evaluation inputs and measurement conditions.

---

## 9. Task-Specific Evaluation

Custom preservation metrics were developed to evaluate
technical translation requirements.

### 9.1 Terminology Preservation Rate

The Terminology Preservation Rate (TPR) measures the
percentage of expected protected terms retained in
the generated translation.

$$
TPR = \frac{PreservedTerms}{ExpectedTerms} \times 100
$$

Each canonical protected term is counted once per sample.

The terminology glossary contains 50 canonical entries
across three technical domains.

### 9.2 Numerical Preservation Rate

The Numerical Preservation Rate (NPR) measures the
retention of extracted numerical values.

$$
NPR = \frac{PreservedNumbers}{ExpectedNumbers} \times 100
$$

The evaluation accounts for decimal separators, thousands
separators, percentages, signs and repeated numerical values.

### 9.3 Mathematical Symbol Preservation Rate

The Mathematical Symbol Preservation Rate (MSPR) measures
the retention of mathematical symbols and operators.

$$
MSPR = \frac{PreservedSymbols}{ExpectedSymbols} \times 100
$$

### 9.4 Code Preservation Rate

Strict Code Preservation Rate (CPR) requires exact
preservation of code content and Markdown delimiters.

$$
CPR = \frac{PreservedSnippets}{ExpectedSnippets} \times 100
$$

A supplementary content-only diagnostic checks whether
the original snippet text appears in the translation.

### 9.5 Overall Preservation Results

| Metric | Samples | Expected | Preserved | Missing | Rate |
|---|---:|---:|---:|---:|---:|
| Terminology | 22 | 29 | 2 | 27 | 6.90% |
| Numerical | 10 | 22 | 22 | 0 | 100.00% |
| Mathematical Symbols | 2 | 4 | 1 | 3 | 25.00% |
| Code (Strict) | 3 | 4 | 0 | 4 | 0.00% |
| Code (Content) | 3 | 4 | 4 | 0 | 100.00% |

### 9.6 Terminology Preservation by Category

| Category | Expected | Preserved | TPR |
|---|---:|---:|---:|
| Machine Learning | 16 | 0 | 0.00% |
| Data Science | 4 | 0 | 0.00% |
| Software Engineering | 9 | 2 | 22.22% |

Only one of the 20 unique protected terms was preserved
at least once.

Both preserved terminology entries corresponded to API.

---

## 10. Error Analysis

### 10.1 Overall Error Distribution

| Metric | Value |
|---|---:|
| Total Samples | 50 |
| Applicable Samples | 28 |
| Samples with Preservation Errors | 24 |
| Samples without Detected Preservation Errors | 26 |
| Overall Preservation Error Rate | 48.00% |
| Applicable Preservation Error Rate | 85.71% |

The applicable preservation error rate measures violations
of project-specific preservation requirements.

It does not represent the overall translation error rate.

### 10.2 Error Types

| Error Type | Affected Samples |
|---|---:|
| Terminology | 21 |
| Code Formatting | 3 |
| Mathematical Symbols | 2 |
| Numerical | 0 |

A single translation may contain multiple error types.

### 10.3 Error Distribution by Category

| Category | Applicable | Errors | Error Rate |
|---|---:|---:|---:|
| Machine Learning | 13 | 13 | 100.00% |
| Software Engineering | 8 | 7 | 87.50% |
| Data Science | 6 | 4 | 66.67% |
| Academic | 1 | 0 | 0.00% |
| General | 0 | 0 | N/A |

### 10.4 High COMET Scores with Preservation Errors

Of the 33 translations receiving a COMET score of at
least 0.90, 12 contained preservation errors.

| Sample | COMET | Observed Issue |
|---|---:|---|
| TR-0030 | 0.9465 | Translation of data leakage |
| TR-0019 | 0.9464 | Translation of deployment |
| TR-0034 | 0.9425 | Missing comparison operator |
| TR-0010 | 0.9265 | Missing protected terminology |
| TR-0012 | 0.9235 | Missing mathematical symbols |

The threshold of 0.90 was selected for exploratory analysis.

### 10.5 Representative Translation Failures

#### Technical Terminology — TR-0001

**Source**

> The neural network uses dropout to reduce overfitting.

**Prediction**

> Sinir ağı, fazla takılmayı azaltmak için bırakma kullanır.

**Issue**

Both protected technical terms were lost, resulting in
an inappropriate technical translation.

#### Mathematical Expression — TR-0012

**Source**

> When the learning rate was set to α = 0.001, the model achieved an accuracy of ≥ 95% without increasing inference latency.

**Prediction**

> Öğrenme oranı = 0.001 olarak ayarlandığında, model çıkarım gecikmesini artırmadan % 95 doğruluk elde etti.

**Issue**

The numerical values were retained, but the symbols α
and ≥ were omitted.

#### Code Formatting — TR-0021

**Source**

> You can install the required libraries by running `pip install -r requirements.txt`.

**Prediction**

> Gerekli kütüphaneleri pip install -r requirements.txt çalıştırarak yükleyebilirsiniz.

**Issue**

The command content was preserved while the original
Markdown delimiters were removed.

#### Semantic Accuracy — TR-0014

**Source**

> A lower training loss does not necessarily indicate better performance on unseen data, especially when the model has a large number of parameters.

**Prediction**

> Daha düşük bir eğitim kaybı, özellikle model çok sayıda parametreye sahip olduğunda, görünmeyen verilerde daha iyi performans göstermemelidir.

**Issue**

The translation changes an uncertain relationship into
a statement of obligation.

This example demonstrates the need for semantic evaluation
and manual review alongside preservation metrics.

---

## 11. Limitations

The current evaluation has several limitations.

- The custom development dataset contains only 50 samples.
- Mathematical symbol evaluation covers four symbols.
- Code preservation evaluation covers four snippets.
- The initial model comparison used ten distinct sentences.
- Domain-level sample sizes are limited.
- Reference translations represent a single preferred wording.
- Protected terminology violations may remain linguistically valid.
- Numerical extraction does not cover all scientific notation.
- Numerical matching does not verify relationships between values.
- Symbol matching does not establish mathematical equivalence.
- Automated metrics cannot guarantee semantic correctness.
- The development datasets have informed project decisions.

An independent held-out evaluation is required before
drawing final conclusions about model generalization.

---

## 12. Proposed Fine-Tuning Strategy

### 12.1 Training Data Preparation

The planned training corpus will combine:

- Public English-Turkish parallel datasets.
- Technical documentation.
- Domain-specific English-Turkish translation pairs.
- Custom terminology-aware examples.
- General-domain examples for capability retention.

Training data will undergo licensing review, quality
filtering, deduplication and evaluation-set overlap checks.

### 12.2 Pilot Experiment

An initial pilot experiment using approximately 1,000
curated translation pairs is proposed.

The objectives are to:

- Verify the training pipeline.
- Measure memory consumption and training time.
- Assess terminology adaptation.
- Detect early signs of overfitting.
- Evaluate general translation quality regression.

Training data volume will be increased based on
experimental results.

### 12.3 Translation Pipeline Improvements

Additional experiments will investigate:

- Terminology-aware fine-tuning.
- Glossary-guided translation.
- Mathematical expression protection.
- Code and Markdown protection.
- Placeholder-based preprocessing and restoration.
- Post-translation preservation checks.

### 12.4 Evaluation Objectives

Future experiments will compare fine-tuned models with
the current baseline using identical evaluation data
and controlled inference settings.

The primary objectives are to:

1. Improve terminology preservation.
2. Preserve numerical accuracy.
3. Improve mathematical symbol retention.
4. Preserve code content and formatting.
5. Maintain general translation quality.
6. Maintain acceptable inference performance.
7. Improve semantic accuracy and fluency.

---

## 13. Reproducibility

### Experiment Artifacts

| Experiment | Directory |
|---|---|
| OPUS-MT Baseline | [01_opus_mt](../experiments/01_opus_mt/) |
| NLLB-200 Baseline | [02_nllb](../experiments/02_nllb/) |
| TranslateGemma Baseline | [03_translategemma](../experiments/03_translategemma/) |
| FLORES+ Exploration | [04_flores_exploration](../experiments/04_flores_exploration/) |
| Translation Quality | [05_opus_mt_quality](../experiments/05_opus_mt_quality/) |
| COMET Evaluation | [06_comet](../experiments/06_comet/) |
| Task-Specific Evaluation | [07_task_specific_evaluation](../experiments/07_task_specific_evaluation/) |

### Supporting Resources

- [Model Selection](../docs/model_selection.md)
- [Translation Guidelines](../docs/translation_guidelines.md)
- [Terminology Glossary](../configs/terminology.yaml)
- [Default Configuration](../configs/default.yaml)
- [Custom Development Dataset](../data/evaluation/custom/dev.json)
- [Evaluation Modules](../src/translatetr/evaluation/)
- [Notebooks](../notebooks/)
- [Unit Tests](../tests/)

### Software Validation

At the completion of the baseline evaluation phase:

| Validation | Result |
|---|---:|
| Unit Tests Passed | 296 |
| Failed Tests | 0 |
| Statement Coverage | 100% |
| Ruff Checks | Passed |

---

## 14. Conclusions

OPUS-MT provides an efficient foundation for local
English-to-Turkish translation.

The baseline achieved comparable aggregate translation
quality scores across the custom and FLORES+ development
datasets.

The most significant project-specific weakness was
technical terminology preservation, with only 2 of 29
expected terminology entries retained.

Mathematical symbol omission and Markdown formatting
loss also require dedicated improvements.

The next development phase will focus on training data
engineering, followed by controlled fine-tuning and
translation pipeline experiments.

The results documented in this report will serve as the
reference point for measuring subsequent improvements.