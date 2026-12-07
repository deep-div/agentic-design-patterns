from langchain_openai import ChatOpenAI

from packages.core.config import settings

llm = ChatOpenAI(
    base_url=settings.openai_endpoint,
    api_key=settings.openai_api_key,
    model=settings.openai_model,
)
