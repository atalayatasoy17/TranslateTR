"""Dynamic programming based bilingual sentence alignment."""

from dataclasses import dataclass

import numpy as np

type Span = tuple[int, int]
type SpanEmbeddings = dict[Span, np.ndarray]


@dataclass(frozen=True)
class AlignmentConfig:
    """Configuration for sentence alignment scoring."""

    similarity_offset: float = 0.60
    merge_penalty: float = 0.05
    skip_penalty: float = 0.15
    max_merge_size: int = 2


@dataclass(frozen=True)
class AlignmentStep:
    """A single sentence alignment operation."""

    source_indices: tuple[int, ...]
    target_indices: tuple[int, ...]
    similarity: float | None
    score: float

    @property
    def operation(self) -> str:
        return f"{len(self.source_indices)}:{len(self.target_indices)}"


def generate_sentence_spans(
    sentences: list[str],
    max_size: int = 2,
) -> dict[Span, str]:
    """Generate consecutive sentence combinations."""

    if max_size < 1:
        raise ValueError("max_size must be positive.")

    spans = {}

    for start in range(len(sentences)):
        for size in range(1, max_size + 1):
            end = start + size

            if end > len(sentences):
                break

            spans[(start, size)] = " ".join(sentences[start:end])

    return spans


def alignment_score(
    similarity: float | None,
    source_size: int,
    target_size: int,
    config: AlignmentConfig,
) -> float:
    """Calculate the score of an alignment operation."""

    if (source_size, target_size) in {(1, 0), (0, 1)}:
        return -config.skip_penalty

    if (
        min(source_size, target_size) != 1
        or max(source_size, target_size) > config.max_merge_size
    ):
        raise ValueError("Unsupported alignment operation.")

    if similarity is None or not np.isfinite(similarity):
        raise ValueError("Invalid similarity score.")

    merge_count = source_size + target_size - 2

    return similarity - config.similarity_offset - merge_count * config.merge_penalty


def align_sentences(
    source_embeddings: SpanEmbeddings,
    target_embeddings: SpanEmbeddings,
    source_count: int,
    target_count: int,
    config: AlignmentConfig = AlignmentConfig(),
) -> list[AlignmentStep]:
    """Find the optimal monotonic sentence alignment.

    Input embeddings must be L2-normalized.
    """

    if source_count < 0 or target_count < 0:
        raise ValueError("Sentence counts cannot be negative.")

    if config.max_merge_size < 1:
        raise ValueError("max_merge_size must be positive.")

    dp = np.full(
        (source_count + 1, target_count + 1),
        -np.inf,
        dtype=np.float64,
    )

    dp[0, 0] = 0.0

    backpointers = {}

    operations = [(1, 1)]

    for size in range(2, config.max_merge_size + 1):
        operations.extend([(1, size), (size, 1)])

    operations.extend([(1, 0), (0, 1)])

    for i in range(source_count + 1):
        for j in range(target_count + 1):
            if not np.isfinite(dp[i, j]):
                continue

            for source_size, target_size in operations:
                next_i = i + source_size
                next_j = j + target_size

                if next_i > source_count or next_j > target_count:
                    continue

                similarity = None

                if source_size and target_size:
                    source_vector = source_embeddings[(i, source_size)]

                    target_vector = target_embeddings[(j, target_size)]

                    similarity = float(source_vector @ target_vector)

                score = alignment_score(
                    similarity,
                    source_size,
                    target_size,
                    config,
                )

                candidate_score = dp[i, j] + score

                if candidate_score > dp[next_i, next_j]:
                    dp[next_i, next_j] = candidate_score

                    backpointers[(next_i, next_j)] = (
                        i,
                        j,
                        similarity,
                        score,
                    )

    alignment = []

    i, j = source_count, target_count

    while (i, j) != (0, 0):
        previous_i, previous_j, similarity, score = backpointers[(i, j)]

        alignment.append(
            AlignmentStep(
                source_indices=tuple(range(previous_i, i)),
                target_indices=tuple(range(previous_j, j)),
                similarity=similarity,
                score=score,
            )
        )

        i, j = previous_i, previous_j

    alignment.reverse()

    return alignment
