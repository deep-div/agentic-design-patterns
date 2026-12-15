from fastapi import FastAPI
import uvicorn

from apps.api.v1.endpoints.health import router as health_router
from apps.api.v1.router import router as chat_router
from apps.api.v1.endpoints.test import router as test_router

app = FastAPI(title="APIs")
app.include_router(health_router)
app.include_router(chat_router)
app.include_router(test_router)



if __name__ == "__main__":
    uvicorn.run("apps.api.main:app", host="0.0.0.0", port=8000, reload=False)


# python -m apps.api.main
