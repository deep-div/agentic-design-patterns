from fastapi import FastAPI
import uvicorn

from apps.api.health import router as health_router
from apps.api.v1.router import chat_router

app = FastAPI(title="APIs")
app.include_router(health_router)
app.include_router(chat_router)


if __name__ == "__main__":
    uvicorn.run("apps.api.main:app", host="0.0.0.0", port=8000, reload=False)


# python -m apps.api.main
