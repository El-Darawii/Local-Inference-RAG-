from pymongo import MongoClient
from langchain_ollama import OllamaEmbeddings
import certifi
import time

# CREDENTIALS
URI = "mongodb+srv://darawi:QMafKRg0cHzP96eI@cluster0.ft3wn9v.mongodb.net/?appName=Cluster0"
DB_NAME = "simple_rag_db"
COL_NAME = "knowledge"
INDEX_NAME = "default"

def debug_retrieval():
    print(f"--- Debugging Retrieval (No Unicode) ---")
    
    try:
        client = MongoClient(URI, tlsCAFile=certifi.where())
        db = client[DB_NAME]
        collection = db[COL_NAME]
        
        # 1. List Search Indexes
        print("\n[1] Checking Search Indexes...")
        try:
            indexes = list(collection.list_search_indexes())
            if not indexes:
                print("WARNING: No Search Indexes found on this collection!")
            else:
                print(f"Found {len(indexes)} index(es):")
                for idx in indexes:
                    print(f" - Name: '{idx['name']}' | Type: {idx.get('type', 'search')} | Status: {idx.get('status', 'unknown')}")
                    # Print definition if available
                    if 'latestDefinition' in idx:
                        print(f"   Definition: {idx['latestDefinition']}")
        except Exception as e:
            print(f"Could not list indexes: {e}")

        # 2. Check Document Count
        count = collection.count_documents({})
        print(f"\n[2] Total Documents: {count}")
        if count == 0:
            return

        # 3. Aggregation Test
        print(f"\n[3] Testing $vectorSearch on index '{INDEX_NAME}'...")
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        query_vec = embeddings.embed_query("daily routine")
        
        pipeline = [
            {
                "$vectorSearch": {
                    "index": INDEX_NAME,
                    "path": "embedding",
                    "queryVector": query_vec,
                    "numCandidates": 100,
                    "limit": 5
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "text": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        try:
            results = list(collection.aggregate(pipeline))
            if results:
                print(f"SUCCESS: Found {len(results)} results.")
                print(results)
            else:
                print("FAILURE: No results found.")
                print("This means the index exists (no error thrown) but isn't matching any documents.")
                print("Possible reasons: Indexing latency, Dimension mismatch, or Filter mismatch.")
                
        except Exception as e:
            print(f"Aggregation Failed: {e}")

    except Exception as e:
        print(f"Global Error: {e}")

if __name__ == "__main__":
    debug_retrieval()
