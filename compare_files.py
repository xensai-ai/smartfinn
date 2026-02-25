import os
import time
from google import genai
from google.genai import types  # For EmbedContentConfig
from pinecone import Pinecone

# ────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────
# Use env var in production; hard-code only for quick local testing
os.environ["GEMINI_API_KEY"] = "AIzaSyBwA0UJx53HWB8SnLzf5w1rdO7UjkciL8E"  # Remove/comment after testing!

PINECONE_API_KEY = "pcsk_52HYzM_NTwY6fQ1pqJ7iBPMsS7WPZFaPzGmvp2vCuL33kL5f7gn8JUgeiY88UQW87ihibj"
PINECONE_INDEX_HOST = "file-comparison-3xm822k.svc.aped-4627-b74a.pinecone.io"  # NO https:// prefix

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-1.5-flash"

# ────────────────────────────────────────────────
# Initialize clients
# ────────────────────────────────────────────────
client = genai.Client()  # Uses GEMINI_API_KEY from env
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_INDEX_HOST)

# ────────────────────────────────────────────────
# Helper functions
# ────────────────────────────────────────────────
def chunk_text(text, chunk_size=400):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size // 2  # overlap for better context
    return chunks


def get_embeddings(chunks, batch_size=1):  # batch=1 is safest for free tier & response structure
    """Generate embeddings safely"""
    all_embeddings = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type="retrieval_document",
                    output_dimensionality=1024  # MUST match your Pinecone index dimension!
                )
            )
            # Correct parsing: response.embedding.values
            vector = response.embedding.values
            all_embeddings.append(vector)

            print(f"Embedded {len(batch)} chunk(s) successfully | Vector len: {len(vector)}")
            time.sleep(1.2)  # Conservative rate-limit backoff
        except Exception as e:
            print(f"Embedding error on batch starting at {i}: {e}")
            time.sleep(10)
    return all_embeddings


def read_file(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read().strip()


# ────────────────────────────────────────────────
# Main comparison logic
# ────────────────────────────────────────────────
def compare_files(file1_path, file2_path):
    print("Reading files...")
    text1 = read_file(file1_path)
    text2 = read_file(file2_path)
    chunks1 = chunk_text(text1)
    chunks2 = chunk_text(text2)
    print(f"File 1: {len(chunks1)} chunks | File 2: {len(chunks2)} chunks")

    print("Generating embeddings...")
    embeds1 = get_embeddings(chunks1)
    embeds2 = get_embeddings(chunks2)

    print("Embeddings generated:", len(embeds1), "for file1 |", len(embeds2), "for file2")
    if len(embeds1) != len(chunks1) or len(embeds2) != len(chunks2):
        raise ValueError("Embedding count mismatch – check API response or rate limits")

    # Debug: print sample vector
    if embeds1:
        print("Sample embedding (first 5 values):", embeds1[0][:5])

    print("Upserting File 1 chunks to Pinecone...")
    vectors = []
    for i, (chunk, emb) in enumerate(zip(chunks1, embeds1)):
        vectors.append((f"file1_{i}", emb, {"text": chunk, "source": "file1"}))

    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i:i + batch_size])
        time.sleep(1)

    print("Querying similarities...")
    similarities = []
    for i, emb in enumerate(embeds2):
        try:
            res = index.query(
                vector=emb,
                top_k=3,
                include_metadata=True,
                filter={"source": {"$eq": "file1"}}
            )
            for match in res.matches:
                if match.score > 0.78:
                    similarities.append({
                        "file2_text": chunks2[i][:200] + "...",
                        "file1_text": match.metadata["text"][:200] + "...",
                        "score": round(match.score, 3)
                    })
        except Exception as e:
            print(f"Query error on chunk {i}: {e}")

    if not similarities:
        print("No strong similarities found (try lowering threshold to 0.7 or lower).")
        return

    print("Generating AI summary...")
    prompt = f"""
You are a document comparison expert.
Here are the most similar chunk pairs between two files (similarity scores shown):
{similarities}

Provide a clear, concise summary:
- Main overlapping topics / repeated content
- Key differences
- Overall similarity level (low/medium/high)
Keep it under 400 words.
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=[{"role": "user", "parts": [{"text": prompt}]}]
    )

    print("\n" + "="*60)
    print("AI-Generated File Comparison:")
    print(response.text)
    print("="*60)

    print("Cleaning up Pinecone index...")
    index.delete(delete_all=True)
    print("Done.")


if __name__ == "__main__":
    # Use relative paths if files are in same dir as script; otherwise full raw paths
    compare_files(
        r"D:\Xensai\Smartfinn\Compare\Code\file1.txt",
        r"D:\Xensai\Smartfinn\Compare\Code\file2.txt"
    )