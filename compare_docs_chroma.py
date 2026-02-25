# Program: Upload files from directory to ChromaDB (persistent local),
# show semantic similarity, and let user input a prompt for AI comparison
#
# Requirements (run once):
#   pip install chromadb sentence-transformers pypdf2
#
# Notes:
# - Data saved in "D:/Xensai/chroma_db"
# - Each file embedded as one whole document
# - After similarity scores, you can enter a custom prompt/question
#   → program prepares text ready to paste into ChatGPT/Claude/Gemini

import os
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import PyPDF2
from sentence_transformers.util import cos_sim

# ────────────────────────────────────────────────
#  Configuration
# ────────────────────────────────────────────────
DIRECTORY    = r"D:\Xensai\Smartfinn\Compare\Data"
PERSIST_PATH = r"D:\Xensai\chroma_db"
COLLECTION_NAME = "file_comparison"
EMBED_MODEL  = "all-MiniLM-L6-v2"

# ────────────────────────────────────────────────
#  Initialize ChromaDB
# ────────────────────────────────────────────────
client = chromadb.PersistentClient(path=PERSIST_PATH)

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name=EMBED_MODEL,
    # device="cuda"  # uncomment if GPU available
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

print(f"Collection: {COLLECTION_NAME}")
print(f"Storage:    {os.path.abspath(PERSIST_PATH)}\n")

# ────────────────────────────────────────────────
#  Helper: extract text
# ────────────────────────────────────────────────
def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        elif ext == ".pdf":
            text = ""
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"
            return text.strip()
        else:
            print(f"  Skipping: {ext}")
            return ""
    except Exception as e:
        print(f"  Error {os.path.basename(file_path)}: {e}")
        return ""

# ────────────────────────────────────────────────
#  Step 1: Load / update files
# ────────────────────────────────────────────────
added_count = 0
print("Processing files...\n")

for filename in sorted(os.listdir(DIRECTORY)):
    file_path = os.path.join(DIRECTORY, filename)
    if not os.path.isfile(file_path):
        continue

    text = extract_text(file_path)
    if not text:
        continue

    file_id = filename

    existing = collection.get(ids=[file_id])
    if existing["ids"]:
        collection.update(ids=[file_id], documents=[text])
        print(f"  Updated → {filename}")
    else:
        collection.add(ids=[file_id], documents=[text])
        print(f"  Added   → {filename}")

    added_count += 1

print(f"\nTotal documents: {collection.count()}")
print(f"New/updated:     {added_count}\n")

# ────────────────────────────────────────────────
#  Step 2: Pairwise cosine similarity
# ────────────────────────────────────────────────
if collection.count() < 2:
    print("Not enough files to compare.")
    exit()

print("Semantic similarity (cosine 0–1):\n")

results = collection.get(include=["embeddings", "documents"])
embeddings = results["embeddings"]
ids        = results["ids"]
texts      = results["documents"]   # full texts for later prompt

for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        score = cos_sim(embeddings[i], embeddings[j]).item()
        print(f"{ids[i]:<38} vs {ids[j]:<38} : {score:.4f}")

print("\n> 0.85  → very similar")
print("0.60–0.85 → related with differences")
print("< 0.50  → quite different\n")

# ────────────────────────────────────────────────
#  Step 3: Ask user for custom comparison prompt
# ────────────────────────────────────────────────
print("You can now enter a question/prompt to compare the documents.")
print("Examples:")
print('  "Which version has stricter data protection rules?"')
print('  "Summarize the main changes between these versions"')
print('  "Compare obligations and risks"')
print("Press Enter without typing to skip.\n")

user_prompt = input("Your prompt: ").strip()

if user_prompt:
    print("\n" + "═" * 70)
    print("Copy the block below and paste it into ChatGPT / Claude / Gemini:\n")

    print("I have the following document versions. Please answer the question below.\n")

    for idx, (file_id, content) in enumerate(zip(ids, texts), 1):
        preview = content[:800].replace("\n", " ").strip() + "..." if len(content) > 800 else content
        print(f"Document {idx}: {file_id}")
        print(f"Content preview:\n{preview}\n")
        print("─" * 60)

    print("\nQuestion / instruction:")
    print(user_prompt)
    print("\nPlease provide a clear, structured answer comparing the documents based on the question.")
    print("═" * 70 + "\n")

else:
    print("No custom prompt entered → skipping detailed comparison.\n")

print("Done.")