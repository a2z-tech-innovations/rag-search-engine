from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import load_movies
from .semantic_search import cosine_similarity


class MultimodalSearch:
    def __init__(self, model_name="clip-ViT-B-32", documents=None):
        self.model = SentenceTransformer(model_name)
        self.documents = documents or []
        self.texts = [
            f"{doc['title']}: {doc['description']}" for doc in self.documents
        ]
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True) if self.texts else []

    def embed_image(self, image_path: str):
        image = Image.open(image_path)
        return self.model.encode([image])[0]

    def search_with_image(self, image_path: str, limit: int = 5) -> list[dict]:
        image_embedding = self.embed_image(image_path)
        scored = []
        for i, (doc, text_emb) in enumerate(zip(self.documents, self.text_embeddings)):
            score = cosine_similarity(image_embedding, text_emb)
            scored.append({
                "id": doc.get("id", i),
                "title": doc.get("title", ""),
                "description": doc.get("description", ""),
                "score": score,
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]


def verify_image_embedding(image_path: str) -> None:
    ms = MultimodalSearch()
    embedding = ms.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search_command(image_path: str) -> list[dict]:
    documents = load_movies()
    ms = MultimodalSearch(documents=documents)
    return ms.search_with_image(image_path)
