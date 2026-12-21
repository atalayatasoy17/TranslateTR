# TranslateTR

English-to-Turkish translation for general, academic, and technical writing

**Phase 00 · Project specification · Draft 0.1**

## Purpose

Help readers understand English prose in natural Turkish while preserving the author's claims, qualifications, and terminology. Build a reproducible ML portfolio project that documents what improves translation quality and what each improvement costs on an Apple M5 Pro with 24 GB of unified memory.

## Reader experience

A reader pastes an English paragraph into a local web app and receives Turkish text they can copy. The translation should resolve references across sentences, preserve the order of ideas, and use idiomatic Turkish. If an input exceeds the supported length, the app must explain the limit instead of silently dropping text.

The first release covers general prose, academic writing, AI, software engineering, science, and business. Evaluate these areas separately so that gains in technical writing cannot hide losses elsewhere.

## Translation policy

- Preserve claims, negation, uncertainty, quantities, units, and comparisons. Avoid unsupported explanations and missing details.
- Use the paragraph as the initial context window. Resolve references such as “the former” and “the latter” when the source makes them clear.
- Keep “Machine Learning”, “Deep Learning”, and “overfitting” in English in their technical senses. Allow sentence-appropriate capitalization and Turkish suffixes. Translate “dataset” as “veri kümesi”.
- Treat other terminology decisions as open. Review proposed entries with examples in different contexts before adding them.
- Prefer natural Turkish syntax. Multiple translations can satisfy the same requirements.

## Acceptance examples

These examples guide development and are excluded from the held-out test set.

### Terminology and uncertainty

> Deep learning models may overfit when trained on small datasets.

> Küçük veri kümeleriyle eğitilen Deep Learning modellerinde overfitting görülebilir.

Check that the translation expresses a possibility and preserves the technical concepts.

### Context and comparison

> We trained two models. The former trained faster, but the latter made fewer errors.

> İki model eğittik. İlk model daha hızlı eğitildi, ancak ikinci model daha az hata yaptı.

Check that the first model retains the speed advantage and the second retains the error advantage.

### Numerical fidelity and negation

> The error rate fell from 12% to 9%, but the improvement was not statistically significant.

> Hata oranı %12’den %9’a düştü, ancak bu iyileşme istatistiksel olarak anlamlı değildi.

Check both endpoints, the direction of change, and the negative statistical conclusion.

## Experiments and evaluation

1. Run a pretrained translation model locally and record its unmodified outputs.
2. Compare independent sentence translation with paragraph translation using the same model and decoding settings.
3. Compare the baseline with a glossary, fine-tuning on curated parallel data, and both interventions together.
4. Evaluate inference optimizations against the same quality checks. Consider an instruction-tuned language model as an additional comparison if resources allow.

Start with a proposed 50-example development pilot. Label each example by domain and phenomenon. Split by source document and remove near duplicates across splits before training. Reserve a separate test set for final evaluation. Record data provenance, licenses, and redistribution rights.

Report chrF++, BLEU, and a suitable COMET score where supported. Review Turkish fluency and meaning manually. For terminology, numbers, negation, uncertainty, and reference resolution, report correct cases over applicable cases. Log omissions and unsupported additions with examples. Treat automatic checks as flags for review.

Measure warm inference latency and peak memory on the target Mac using fixed inputs. Record model revision, decoding settings, software versions, and training configuration. Set quantitative targets after the pilot and before comparing tuned models on the final test set.

## Delivery plan

| Milestone | Evidence of completion |
| --- | --- |
| Baseline | Reproducible local translation and a first error analysis |
| Evaluation | Annotated pilot, scoring scripts, and baseline report |
| Fine-tuning | Curated dataset, training configuration, checkpoint, and comparison with baseline |
| Application | Local web interface with paragraph translation and visible input limits |
| Release | Held-out results, offline smoke test after download, setup instructions, model card, dataset card, and limitations |

Develop and run inference locally. Use free Colab or Kaggle GPU resources for training if needed and available. Only upload data permitted for that environment. Verify offline operation with networking disabled after all required files have been downloaded.

Model family, training method, framework, and web stack remain open. PDF translation, persistent history, and feedback collection are optional later features.

## Learning workflow

Use English for repository documentation and Turkish for discussion. Assume intermediate ML and NLP knowledge. For each milestone, explain the relevant theory, predict an outcome, run a small experiment, inspect errors, and document the decision.
