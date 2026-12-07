from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_model: str
    openai_endpoint: str
    openai_api_key: str
    openai_api_version: str

    huggingface_token: str
    web_search_key: str
    weather_key: str
    
settings = Settings()