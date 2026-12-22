# TranslateTR — Translation Guidelines

Version 1.0.0

## 1. Objective

Translate English text into natural, accurate, and
context-aware Turkish while maintaining technical
precision and terminology consistency.

## 2. Core Translation Principles

- Preserve the original meaning.
- Produce natural and grammatically correct Turkish.
- Maintain contextual relationships across sentences.
- Preserve the author's intent and level of certainty.
- Avoid unnecessary additions and omissions.
- Follow the project terminology glossary.

## 3. Technical Terminology

Technical terminology follows three policies.

| Policy | Description |
|---|---|
| Preserve | Retain the English technical term. |
| Translate | Use the approved Turkish equivalent. |
| Contextual | Select the appropriate translation based on context. |

The terminology glossary is maintained in
`configs/terminology.yaml`.

### Example

**Source**

Deep learning models are prone to overfitting
when trained on small datasets.

**Expected translation**

Deep learning modelleri, küçük veri kümeleriyle
eğitildiklerinde overfitting sorununa yatkındır.

## 4. Capitalization

- Follow Turkish sentence capitalization rules.
- Preserve established acronyms and proper nouns.
- Preserve case-sensitive technical identifiers.
- Use lowercase English terms within sentences
  unless established capitalization requires otherwise.

## 5. Turkish Suffixes

Prefer natural Turkish constructions when incorporating
English technical terms.

**Preferred**

Model overfitting sorununa karşı dayanıklıdır.

**Alternative**

Model overfitting'e karşı dayanıklıdır.

Avoid unnecessary or grammatically awkward constructions.

## 6. Semantic Accuracy

The translation must preserve:

- Entities and relationships
- Technical concepts
- Temporal expressions
- Causal relationships
- Comparisons
- Quantities
- Negation
- Modality

## 7. Context Awareness

Resolve pronouns, references, and relationships using
the surrounding context.

**Source**

We evaluated two models. The former was faster,
whereas the latter achieved higher accuracy.

**Expected translation**

İki modeli değerlendirdik. İlk model daha hızlı
çalışırken ikinci model daha yüksek doğruluk elde etti.

## 8. Modality and Uncertainty

Preserve the original degree of certainty.

| English | Possible Turkish equivalent |
|---|---|
| may improve | artırabilir |
| might cause | neden olabilir |
| is likely to | büyük olasılıkla |
| does not necessarily | her zaman ... anlamına gelmez |
| is expected to | beklenmektedir |

These examples must be interpreted in context.

## 9. Numerical Accuracy

- Preserve numerical values and measurement units.
- Preserve percentages, ranges, and signs.
- Follow Turkish numerical formatting conventions
  in natural-language prose.
- Preserve the original numerical notation in code
  and executable expressions.

| Source | Expected |
|---|---|
| 95.5% | %95,5 |
| 0.001 | 0,001 |
| 25 ms | 25 ms |
| 16 GB | 16 GB |

## 10. Mathematical Expressions

Preserve mathematical symbols and relationships,
including:

- α, β, λ
- ≤, ≥, ≠
- ±, ×, ÷
- ∑, ∫, √
- →, ∞, ≈

Do not change the mathematical meaning of an expression.

## 11. Code and Identifiers

Preserve:

- Source code
- Variable names
- Function names
- File paths
- URLs
- API endpoints
- Command-line arguments
- Package names
- Configuration keys

## 12. Fluency

Use natural Turkish sentence structures.

Avoid literal translations of English expressions when
a more natural Turkish construction preserves the meaning.

Maintain an appropriate tone for academic, technical,
and general-domain content.

## 13. Hallucination and Omission

The translation must avoid:

- Unsupported factual additions
- Explanations absent from the source
- Missing sentences or clauses
- Repeated content
- Altered technical relationships
- Changes in certainty or negation

## 14. Output Requirements

Return only the translated text.

Preserve paragraph boundaries, lists, formatting,
and document structure whenever possible.

Do not append commentary or additional explanations.

## 15. Evaluation Requirements

Translation quality will be assessed using:

- BLEU
- chrF++
- COMET
- Terminology accuracy
- Numerical accuracy
- Negation preservation
- Modality preservation
- Human evaluation