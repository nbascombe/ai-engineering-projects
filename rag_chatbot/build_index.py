import os
import chromadb
from rag_chatbot.rag_api import BASE_DIR, load_and_chunk_pdf, load_or_build_collection

def main():
    client = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "chroma_db"))
    try:
        collection = client.get_collection("tennis_rules")
        print("Index already exists.")
    except Exception:
        collection = load_or_build_collection(client, load_and_chunk_pdf())
    print(f"Chunks in index: {collection.count()}")   # expect 86

if __name__ == "__main__":
    main()