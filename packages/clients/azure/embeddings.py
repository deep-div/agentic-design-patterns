from langchain_openai import AzureOpenAIEmbeddings

from packages.core.config import settings

_model = AzureOpenAIEmbeddings(
    azure_endpoint=settings.embeddings_endpoint,
    api_key=settings.embeddings_key,
    api_version=settings.embeddings_api_version,
    model=settings.embedding_model,
)


def embed(text: str) -> list[float]:
    """Embed a single string into a dense vector."""
    return _model.embed_query(text)


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple strings into dense vectors."""
    return _model.embed_documents(texts)
