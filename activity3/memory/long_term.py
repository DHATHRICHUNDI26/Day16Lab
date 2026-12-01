
import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

chroma_client = chromadb.PersistentClient(
    path="memory/chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="user_facts"
)


def embed(text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return response.embeddings[0].values


class LongTermMemory:

    def save_fact(self, fact):
        embedding = embed(fact)

        collection.add(
            ids=[str(collection.count() + 1)],
            documents=[fact],
            embeddings=[embedding]
        )

    def recall_facts(self, query, n_results=3):
        if collection.count() == 0:
            return []

        query_embedding = embed(query)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, collection.count())
        )

        return results["documents"][0]
