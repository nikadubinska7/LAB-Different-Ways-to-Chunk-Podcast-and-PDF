from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

# --------------------------------------------------
# Step 1: Setup paths
# --------------------------------------------------

load_dotenv()

DATA_DIR = Path("data")
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

PDF_PATH = DATA_DIR / "ai_hleg_ethics_guidelines_for_trustworthy_ai.pdf"

# Use the compressed file created with ffmpeg.
# If your audio file has a different name, update this path.
AUDIO_PATH = DATA_DIR / "The_Blueprint_For_Trustworthy_AI_compressed.m4a"

TRANSCRIPT_PATH = OUTPUTS_DIR / "podcast_transcript.txt"


# --------------------------------------------------
# Step 1: Load PDF text
# --------------------------------------------------

def load_pdf_text(pdf_path: Path) -> str:
    """Extract text from a PDF file."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages_text.append(text)

    return "\n\n".join(pages_text)


# --------------------------------------------------
# Step 1: Transcribe podcast audio
# --------------------------------------------------

def transcribe_audio(audio_path: Path, transcript_path: Path) -> str:
    """
    Transcribe audio using OpenAI.
    If transcript already exists, load it instead of calling the API again.
    """
    if transcript_path.exists():
        print(f"Loading existing transcript from: {transcript_path}")
        return transcript_path.read_text(encoding="utf-8")

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    client = OpenAI()

    print("Transcribing audio. This may take a few minutes...")

    with audio_path.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
        )

    transcript_text = transcription.text
    transcript_path.write_text(transcript_text, encoding="utf-8")

    print(f"Transcript saved to: {transcript_path}")
    return transcript_text


# --------------------------------------------------
# Step 2: Fixed-size chunking
# --------------------------------------------------

def fixed_size_chunking(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split text into fixed-size character chunks.
    This is a baseline strategy: simple, predictable, but not context-aware.
    """
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    return splitter.split_text(text)


def preview_chunks(chunks: list[str], label: str, limit: int = 3) -> None:
    """Print a short preview of the first few chunks."""
    print(f"\n--- {label} ---")
    print(f"Total chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:limit], start=1):
        print(f"\nChunk {i}")
        print(f"Characters: {len(chunk)}")
        print(chunk[:300].replace("\n", " "))
        print("...")


# --------------------------------------------------
# Step 3: Recursive character chunking
# --------------------------------------------------

def recursive_chunking(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Split text using recursive character chunking.
    This tries to preserve natural boundaries:
    paragraphs first, then lines, then sentences, then words.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=separators,
    )

    return splitter.split_text(text)


# --------------------------------------------------
# Step 4: Token-based chunking
# --------------------------------------------------

def token_chunking(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split text by token count.
    This is useful for RAG because LLM context windows are token-based.
    """
    splitter = TokenTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return splitter.split_text(text)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens using OpenAI's cl100k_base tokenizer."""
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def preview_token_chunks(chunks: list[str], label: str, limit: int = 3) -> None:
    """Print a short preview of chunks with character and token counts."""
    print(f"\n--- {label} ---")
    print(f"Total chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:limit], start=1):
        print(f"\nChunk {i}")
        print(f"Tokens: {count_tokens(chunk)}")
        print(f"Characters: {len(chunk)}")
        print(chunk[:300].replace("\n", " "))
        print("...")


# --------------------------------------------------
# Step 5: Semantic chunking
# --------------------------------------------------

def semantic_chunking(
    text: str,
    threshold: float = 0.55,
    max_sentences: int = 80,
) -> list[str]:
    """
    Split text based on semantic similarity between neighboring sentences.

    This is slower than fixed, recursive, or token-based chunking because it uses
    embeddings. To keep the lab lightweight, we limit the number of sentences.
    """
    sentences = [s.strip() for s in text.split(". ") if s.strip()]

    if len(sentences) < 2:
        return [text]

    sentences = sentences[:max_sentences]

    print("Loading sentence transformer model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating sentence embeddings...")
    embeddings = model.encode(sentences, normalize_embeddings=True)

    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        similarity = float(np.dot(embeddings[i - 1], embeddings[i]))

        if similarity < threshold:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])

    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")

    return chunks


def preview_semantic_chunks(chunks: list[str], label: str, limit: int = 5) -> None:
    """Print semantic chunk previews."""
    print(f"\n--- {label} ---")
    print(f"Total chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:limit], start=1):
        print(f"\nChunk {i}")
        print(f"Characters: {len(chunk)}")
        print(f"Tokens: {count_tokens(chunk)}")
        print(chunk[:400].replace("\n", " "))
        print("...")


# --------------------------------------------------
# Step 6: Visualize and compare results
# --------------------------------------------------

def save_comparison_outputs(results: list[dict]) -> None:
    """
    Save a comparison table and charts for all chunking strategies.
    """
    df = pd.DataFrame(results)

    csv_path = OUTPUTS_DIR / "chunking_comparison.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nSaved comparison table to: {csv_path}")

    df["label"] = (
        df["strategy"].astype(str)
        + " | size="
        + df["chunk_size"].astype(str)
        + " | overlap="
        + df["overlap"].astype(str)
    )

    x = range(len(df))

    # Chart 1: number of chunks by strategy/configuration
    plt.figure(figsize=(14, 7))
    plt.bar([i - 0.2 for i in x], df["pdf_chunks"], width=0.4, label="PDF")
    plt.bar([i + 0.2 for i in x], df["podcast_chunks"], width=0.4, label="Podcast")

    plt.xticks(x, df["label"], rotation=90)
    plt.ylabel("Number of chunks")
    plt.title("Chunk Count Comparison by Strategy")
    plt.legend()
    plt.tight_layout()

    chunk_count_chart = OUTPUTS_DIR / "chunk_count_comparison.png"
    plt.savefig(chunk_count_chart)
    plt.close()

    print(f"Saved chunk count chart to: {chunk_count_chart}")

    # Chart 2: average character size by strategy/configuration
    plt.figure(figsize=(14, 7))
    plt.bar([i - 0.2 for i in x], df["avg_pdf_chars"], width=0.4, label="PDF")
    plt.bar([i + 0.2 for i in x], df["avg_podcast_chars"], width=0.4, label="Podcast")

    plt.xticks(x, df["label"], rotation=90)
    plt.ylabel("Average chunk size in characters")
    plt.title("Average Chunk Size Comparison")
    plt.legend()
    plt.tight_layout()

    avg_size_chart = OUTPUTS_DIR / "average_chunk_size_comparison.png"
    plt.savefig(avg_size_chart)
    plt.close()

    print(f"Saved average chunk size chart to: {avg_size_chart}")

    print("\nComparison table preview:")
    print(df)


# --------------------------------------------------
# Main execution
# --------------------------------------------------

if __name__ == "__main__":
    print("Loading PDF...")
    pdf_text = load_pdf_text(PDF_PATH)

    print("Loading/transcribing podcast...")
    podcast_text = transcribe_audio(AUDIO_PATH, TRANSCRIPT_PATH)

    print("\n--- Step 1 completed ---")
    print(f"PDF characters: {len(pdf_text):,}")
    print(f"Podcast transcript characters: {len(podcast_text):,}")

    all_results = []

    print("\nPDF preview:")
    print(pdf_text[:500])

    print("\nPodcast transcript preview:")
    print(podcast_text[:500])

    # --------------------------------------------------
    # Step 2: Fixed-size chunking
    # --------------------------------------------------

    print("\n--- Step 2: Fixed-size chunking ---")

    chunk_sizes = [500, 1000, 2000]
    fixed_overlaps = [0, 50, 100]

    fixed_results = []

    for chunk_size in chunk_sizes:
        for overlap in fixed_overlaps:
            pdf_chunks = fixed_size_chunking(
                pdf_text,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )

            podcast_chunks = fixed_size_chunking(
                podcast_text,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )

            fixed_results.append({
                "strategy": "fixed_size",
                "chunk_size": chunk_size,
                "overlap": overlap,
                "pdf_chunks": len(pdf_chunks),
                "podcast_chunks": len(podcast_chunks),
                "avg_pdf_chunk_chars": round(
                    sum(len(c) for c in pdf_chunks) / len(pdf_chunks),
                    2,
                ),
                "avg_podcast_chunk_chars": round(
                    sum(len(c) for c in podcast_chunks) / len(podcast_chunks),
                    2,
                ),
            })

    print("\nFixed-size chunking comparison:")
    for row in fixed_results:
        print(row)

    all_results.extend([
        {
            "strategy": row["strategy"],
            "chunk_size": row["chunk_size"],
            "overlap": row["overlap"],
            "pdf_chunks": row["pdf_chunks"],
            "podcast_chunks": row["podcast_chunks"],
            "avg_pdf_chars": row["avg_pdf_chunk_chars"],
            "avg_podcast_chars": row["avg_podcast_chunk_chars"],
        }
        for row in fixed_results
    ])

    pdf_chunks_fixed = fixed_size_chunking(
        pdf_text,
        chunk_size=1000,
        chunk_overlap=100,
    )

    podcast_chunks_fixed = fixed_size_chunking(
        podcast_text,
        chunk_size=1000,
        chunk_overlap=100,
    )

    preview_chunks(
        pdf_chunks_fixed,
        "PDF fixed-size chunks: 1000 chars / 100 overlap",
    )

    preview_chunks(
        podcast_chunks_fixed,
        "Podcast fixed-size chunks: 1000 chars / 100 overlap",
    )

    # --------------------------------------------------
    # Step 3: Recursive character chunking
    # --------------------------------------------------

    print("\n--- Step 3: Recursive character chunking ---")

    recursive_overlaps = [100, 200]

    recursive_results = []

    for chunk_size in chunk_sizes:
        for overlap in recursive_overlaps:
            pdf_chunks = recursive_chunking(
                pdf_text,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )

            podcast_chunks = recursive_chunking(
                podcast_text,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )

            recursive_results.append({
                "strategy": "recursive_character",
                "chunk_size": chunk_size,
                "overlap": overlap,
                "pdf_chunks": len(pdf_chunks),
                "podcast_chunks": len(podcast_chunks),
                "avg_pdf_chunk_chars": round(
                    sum(len(c) for c in pdf_chunks) / len(pdf_chunks),
                    2,
                ),
                "avg_podcast_chunk_chars": round(
                    sum(len(c) for c in podcast_chunks) / len(podcast_chunks),
                    2,
                ),
            })

    print("\nRecursive chunking comparison:")
    for row in recursive_results:
        print(row)

    all_results.extend([
        {
            "strategy": row["strategy"],
            "chunk_size": row["chunk_size"],
            "overlap": row["overlap"],
            "pdf_chunks": row["pdf_chunks"],
            "podcast_chunks": row["podcast_chunks"],
            "avg_pdf_chars": row["avg_pdf_chunk_chars"],
            "avg_podcast_chars": row["avg_podcast_chunk_chars"],
        }
        for row in recursive_results
    ])

    pdf_chunks_recursive = recursive_chunking(
        pdf_text,
        chunk_size=1000,
        chunk_overlap=200,
    )

    podcast_chunks_recursive = recursive_chunking(
        podcast_text,
        chunk_size=1000,
        chunk_overlap=200,
    )

    preview_chunks(
        pdf_chunks_recursive,
        "PDF recursive chunks: 1000 chars / 200 overlap",
    )

    preview_chunks(
        podcast_chunks_recursive,
        "Podcast recursive chunks: 1000 chars / 200 overlap",
    )

    print("\n--- Step 3 completed ---")

    # --------------------------------------------------
    # Step 4: Token-based chunking
    # --------------------------------------------------

    print("\n--- Step 4: Token-based chunking ---")

    token_chunk_sizes = [500, 1000]
    token_overlaps = [50, 100]

    token_results = []

    for chunk_size in token_chunk_sizes:
        for overlap in token_overlaps:
            pdf_chunks = token_chunking(
                pdf_text,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )

            podcast_chunks = token_chunking(
                podcast_text,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )

            token_results.append({
                "strategy": "token_based",
                "chunk_size_tokens": chunk_size,
                "overlap_tokens": overlap,
                "pdf_chunks": len(pdf_chunks),
                "podcast_chunks": len(podcast_chunks),
                "avg_pdf_tokens": round(
                    sum(count_tokens(c) for c in pdf_chunks) / len(pdf_chunks),
                    2,
                ),
                "avg_podcast_tokens": round(
                    sum(count_tokens(c) for c in podcast_chunks) / len(podcast_chunks),
                    2,
                ),
                "avg_pdf_chars": round(
                    sum(len(c) for c in pdf_chunks) / len(pdf_chunks),
                    2,
                ),
                "avg_podcast_chars": round(
                    sum(len(c) for c in podcast_chunks) / len(podcast_chunks),
                    2,
                ),
            })

    print("\nToken-based chunking comparison:")
    for row in token_results:
        print(row)

    all_results.extend([
        {
            "strategy": row["strategy"],
            "chunk_size": row["chunk_size_tokens"],
            "overlap": row["overlap_tokens"],
            "pdf_chunks": row["pdf_chunks"],
            "podcast_chunks": row["podcast_chunks"],
            "avg_pdf_chars": row["avg_pdf_chars"],
            "avg_podcast_chars": row["avg_podcast_chars"],
        }
        for row in token_results
    ])

    pdf_chunks_tokens = token_chunking(
        pdf_text,
        chunk_size=500,
        chunk_overlap=50,
    )

    podcast_chunks_tokens = token_chunking(
        podcast_text,
        chunk_size=500,
        chunk_overlap=50,
    )

    preview_token_chunks(
        pdf_chunks_tokens,
        "PDF token chunks: 500 tokens / 50 overlap",
    )

    preview_token_chunks(
        podcast_chunks_tokens,
        "Podcast token chunks: 500 tokens / 50 overlap",
    )

    print("\n--- Step 4 completed ---")

    # --------------------------------------------------
    # Step 5: Semantic chunking
    # --------------------------------------------------

    print("\n--- Step 5: Semantic chunking ---")
    print("Running semantic chunking on 5,000-character samples only.")

    pdf_sample = pdf_text[:5000]
    podcast_sample = podcast_text[:5000]

    pdf_chunks_semantic = semantic_chunking(
        pdf_sample,
        threshold=0.55,
        max_sentences=80,
    )

    podcast_chunks_semantic = semantic_chunking(
        podcast_sample,
        threshold=0.55,
        max_sentences=80,
    )

    preview_semantic_chunks(
        pdf_chunks_semantic,
        "PDF semantic chunks: sample only",
    )

    preview_semantic_chunks(
        podcast_chunks_semantic,
        "Podcast semantic chunks: sample only",
    )

    all_results.append({
        "strategy": "semantic_sample",
        "chunk_size": "sample",
        "overlap": "n/a",
        "pdf_chunks": len(pdf_chunks_semantic),
        "podcast_chunks": len(podcast_chunks_semantic),
        "avg_pdf_chars": round(
            sum(len(c) for c in pdf_chunks_semantic) / len(pdf_chunks_semantic),
            2,
        ),
        "avg_podcast_chars": round(
            sum(len(c) for c in podcast_chunks_semantic) / len(podcast_chunks_semantic),
            2,
        ),
    })

    print("\n--- Step 5 completed ---")

    # --------------------------------------------------
    # Step 6: Visualize and compare results
    # --------------------------------------------------

    print("\n--- Step 6: Visualize and compare results ---")

    save_comparison_outputs(all_results)

    print("\n--- Step 6 completed ---")