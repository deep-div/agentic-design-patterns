from fastapi import APIRouter

from apps.api.v1.endpoints.ingestion import router as ingestion_router

router = APIRouter()
router.include_router(ingestion_router)
