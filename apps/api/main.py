from fastapi import FastAPI

from apps.api.v1.router import router

app = FastAPI(title="APIs")
app.include_router(router)


# uvicorn apps.api.main:app --reload
  