from fastapi import APIRouter

from apps.api.v1.endpoints.chat import router as chat_router
from apps.api.v1.endpoints.conversation import router as conversation_router
from apps.api.v1.endpoints.ingestion import router as ingestion_router

router = APIRouter()
router.include_router(chat_router)
router.include_router(ingestion_router)
router.include_router(conversation_router)
