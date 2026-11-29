import time
from typing import List, Optional
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import settings
from app.core.logging import logger


class EmbeddingService:
    """Service for generating dense embeddings using Google Gemini."""

    def __init__(
        self,
        api_key: str = settings.GEMINI_API_KEY,
        model_name: str = settings.EMBEDDING_MODEL,
        dimension: int = settings.EMBEDDING_DIMENSION,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.dimension = dimension

    def _get_embeddings_client(
        self,
        model: str,
        api_key: str,
        dimension: Optional[int] = None,
    ) -> GoogleGenerativeAIEmbeddings:
        clean_model = model.replace("models/", "")
        dim = dimension or self.dimension or settings.EMBEDDING_DIMENSION
        client_kwargs = {
            "model": clean_model,
            "google_api_key": api_key or settings.GEMINI_API_KEY,
        }
        if dim:
            client_kwargs["output_dimensionality"] = dim

        try:
            return GoogleGenerativeAIEmbeddings(**client_kwargs)
        except Exception:
            return GoogleGenerativeAIEmbeddings(
                model=clean_model,
                google_api_key=api_key or settings.GEMINI_API_KEY,
            )

    def embed_documents(
        self,
        texts: List[str],
        api_key: str = None,
        dimension: Optional[int] = None,
    ) -> List[List[float]]:
        """Generates embeddings for document chunks with retry, fallback, and dimension enforcement."""
        active_key = api_key or self.api_key or settings.GEMINI_API_KEY
        if not active_key:
            raise ValueError("Gemini API key is required to generate embeddings.")

        target_dim = dimension or self.dimension or settings.EMBEDDING_DIMENSION

        candidate_models = []
        if self.model_name:
            candidate_models.append(self.model_name.replace("models/", ""))
        for fallback in ["gemini-embedding-001", "gemini-embedding-2", "text-embedding-004"]:
            if fallback not in candidate_models:
                candidate_models.append(fallback)

        last_error = None
        for model in candidate_models:
            try:
                client = self._get_embeddings_client(model, active_key, dimension=target_dim)
                embeddings = client.embed_documents(texts)
                if embeddings and target_dim and len(embeddings[0]) != target_dim:
                    logger.warning(
                        f"Model '{model}' returned dim {len(embeddings[0])}, adjusting to target dim {target_dim}..."
                    )
                    if len(embeddings[0]) > target_dim:
                        embeddings = [vec[:target_dim] for vec in embeddings]
                return embeddings
            except Exception as e:
                last_error = e
                err_msg = str(e)
                if any(x in err_msg for x in ["NOT_FOUND", "404", "not supported", "deprecated"]):
                    logger.warning(f"Embedding model '{model}' unavailable, trying fallback...")
                    continue
                elif "429" in err_msg or "quota" in err_msg.lower():
                    logger.warning("Embedding rate limit reached, waiting 2s...")
                    time.sleep(2)
                    try:
                        client = self._get_embeddings_client(model, active_key, dimension=target_dim)
                        embeddings = client.embed_documents(texts)
                        if embeddings and target_dim and len(embeddings[0]) != target_dim:
                            if len(embeddings[0]) > target_dim:
                                embeddings = [vec[:target_dim] for vec in embeddings]
                        return embeddings
                    except Exception as retry_err:
                        last_error = retry_err
                        continue
                else:
                    raise e

        raise RuntimeError(f"All embedding models failed. Last error: {last_error}")

    def embed_query(
        self,
        query: str,
        api_key: str = None,
        dimension: Optional[int] = None,
    ) -> List[float]:
        """Generates embedding for a single user query."""
        embeddings = self.embed_documents([query], api_key=api_key, dimension=dimension)
        return embeddings[0]


embedding_service = EmbeddingService()
