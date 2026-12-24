"""Prepare English-Turkish parallel training data."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from translatetr.alignment.aligner import (
    AlignmentConfig,
    align_sentences,
    generate_sentence_spans,
)
from translatetr.alignment.embeddings import SentenceEmbedder
from translatetr.config import PROJECT_ROOT
from translatetr.preprocessing.segmentation import segment_sentences

INPUT_PATH = PROJECT_ROOT / "data/raw/dergipark/technical_candidates.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "data/interim/dergipark"


def load_documents(path: Path) -> list[dict]:
    """Load candidate documents from JSONL."""

    with path.open(encoding="utf-8") as file:
        documents = [json.loads(line) for line in file if line.strip()]

    if not documents:
        raise ValueError("No documents found.")

    if len({doc["id"] for doc in documents}) != len(documents):
        raise ValueError("Duplicate document IDs detected.")

    return documents


def process_document(
    document: dict,
    embedder: SentenceEmbedder,
    config: AlignmentConfig,
) -> list[dict]:
    """Segment and align one bilingual document."""

    source = segment_sentences(
        document["abstract_en"],
        "en",
    )

    target = segment_sentences(
        document["abstract_tr"],
        "tr",
    )

    if not source or not target:
        raise ValueError("Empty source or target document.")

    source_spans = generate_sentence_spans(
        source,
        config.max_merge_size,
    )

    target_spans = generate_sentence_spans(
        target,
        config.max_merge_size,
    )

    source_embeddings = embedder.encode_spans(source_spans)
    target_embeddings = embedder.encode_spans(target_spans)

    alignment = align_sentences(
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_count=len(source),
        target_count=len(target),
        config=config,
    )

    records = []

    for index, step in enumerate(alignment):
        source_text = " ".join(source[i] for i in step.source_indices)

        target_text = " ".join(target[i] for i in step.target_indices)

        records.append(
            {
                "document_id": document["id"],
                "alignment_index": index,
                "domain": document["primary_domain"],
                "source": source_text,
                "target": target_text,
                "operation": step.operation,
                "similarity": step.similarity,
                "score": step.score,
                "source_indices": step.source_indices,
                "target_indices": step.target_indices,
                "url": document["url"],
                "doi": document.get("doi"),
                "license": document["license"],
            }
        )

    return records


def main() -> None:
    """Run the sentence alignment pipeline."""

    parser = argparse.ArgumentParser(description="Prepare TranslateTR training data.")

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of documents to process.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Embedding device: cpu, mps or cuda.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    documents = load_documents(INPUT_PATH)

    if args.limit is not None:
        documents = documents[: args.limit]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = (
        "aligned_pairs.jsonl"
        if args.limit is None
        else f"aligned_pairs_sample_{args.limit}.jsonl"
    )

    output_path = OUTPUT_DIR / filename

    print("Documents:", len(documents))
    print("Output:", output_path)

    embedder = SentenceEmbedder(
        device=args.device,
        batch_size=args.batch_size,
    )

    config = AlignmentConfig()

    print("Device:", embedder.model.device)
    print("Configuration:", config)

    operations = Counter()
    failed_documents = []

    start = time.perf_counter()

    with output_path.open("w", encoding="utf-8") as file:
        for index, document in enumerate(documents, start=1):
            try:
                records = process_document(
                    document,
                    embedder,
                    config,
                )

            except ValueError as error:
                failed_documents.append(
                    {
                        "document_id": document["id"],
                        "error": str(error),
                    }
                )
                continue

            for record in records:
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )

                operations[record["operation"]] += 1

            if index % 50 == 0:
                print(f"Processed: {index}/{len(documents)}")

    elapsed = time.perf_counter() - start

    matched_pairs = sum(operations[key] for key in ["1:1", "1:2", "2:1"])

    print("\n" + "=" * 50)
    print("ALIGNMENT SUMMARY")
    print("=" * 50)

    print("Total documents:", len(documents))
    print("Failed documents:", len(failed_documents))
    print("Matched pairs:", matched_pairs)

    for operation in ["1:1", "1:2", "2:1", "1:0", "0:1"]:
        print(f"{operation}: {operations[operation]}")

    print(f"Elapsed time: {elapsed:.2f} seconds")
    print("Saved to:", output_path)

    failure_path = output_path.with_suffix(".errors.json")

    failure_path.write_text(
        json.dumps(
            failed_documents,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed_documents:
        print("Failed document details:", failure_path)


if __name__ == "__main__":
    main()
