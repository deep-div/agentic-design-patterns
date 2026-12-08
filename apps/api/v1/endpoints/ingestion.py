from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from packages.core.logger import logger
from packages.ingestion.search.index import run_index

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


@router.post("/index")
async def index_datasets() -> dict:
    """Rebuild every dataset's LanceDB table from datasets/."""
    logger.info("Ingestion index rebuild requested")
    await run_in_threadpool(run_index)
    logger.info("Ingestion index rebuild completed")
    return {"status": "ok"}
