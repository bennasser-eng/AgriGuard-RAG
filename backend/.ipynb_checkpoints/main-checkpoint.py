"""
Backend for our chatbot API
it is used to generate the chatbot response
"""
import backend.config  # charge le .env, avant tout le reste

# authentification
from backend.routes.auth import router as auth_router
from backend.database import Base, engine
from backend import models

# frontend
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from backend.routes.ask import router as ask_router
from src.Orchestrator import Orchestrator
from backend.routes.search import router as search_router
from backend.routes.conversations import router as conversations_router

from backend.routes.stream import router as stream_router

# Creation de l'orchestrator une seul fois 
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.orchestrator = Orchestrator()
    yield
    app.state.orchestrator.close()

app = FastAPI(title="Agricultural RAG API", version="1.0.0", lifespan=lifespan)


# Autorise le frontend à communiquer avec le backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",  #local
        "https://agriguard-rag-a.streamlit.app",  #streamlit for a demo
        "http://localhost:5173", # for react 
        "https://agri-guard-rag.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


Base.metadata.create_all(bind=engine)
app.include_router(auth_router, prefix="/api/auth")

app.include_router(ask_router, prefix="/api")

app.include_router(search_router, prefix="/api")

app.include_router(conversations_router, prefix="/api")

app.include_router(stream_router, prefix="/api")


@app.get("/health")
def health_check(request: Request):
    try:
        request.app.state.orchestrator.retriever.client.get_collections()
        return {"status": "ok", "qdrant": "up"}
    except Exception:
        return JSONResponse(status_code=503, content={"status": "degraded", "qdrant": "down"},)

        