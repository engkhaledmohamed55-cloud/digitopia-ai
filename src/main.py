from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.routes import router

app = FastAPI(title="Digitopia Judge")

app.include_router(router)

# Serve frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
