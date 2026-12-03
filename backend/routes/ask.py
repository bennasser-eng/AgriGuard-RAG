"""
the chat: models + data retrieval + reasoning
"""

import logging
from typing import Any
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.Orchestrator import Orchestrator
from backend.database import get_db
from backend.models import DailyUsage, Conversation, Message
from backend.auth import get_optional_user_id

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    chat_history: list[ChatMessage] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=3, ge=1, le=10)
    conversation_id: int | None = None

def get_orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator

@router.post("/ask")
@router.post("/chat")
def chat(request: Request, payload: ChatRequest, orchestrator: Orchestrator = Depends(get_orchestrator), db: Session = Depends(get_db)):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    # Limite AVANT l'appel Groq
    today = str(date.today())
    user_id = get_optional_user_id(request)
    limit = 30 if user_id else 5
    key = {"user_id": user_id} if user_id else {"guest_ip": request.client.host if request.client else "unknown"}

    usage = db.query(DailyUsage).filter_by(date=today, **key).first()
    if not usage:
        usage = DailyUsage(date=today, count=0, **key)
        db.add(usage)
        db.commit()
        db.refresh(usage)
    if usage.count >= limit:
        raise HTTPException(status_code=429, detail="Limite quotidienne atteinte.")

    try:
        filters = payload.filters or {}
        result = orchestrator.answer(
            question,
            top_k=payload.top_k,
            culture=filters.get("culture"),
            numero_amm=filters.get("numero_amm"),
            type_usage=filters.get("type_usage"),
        )
        usage.count += 1

        # Sauvegarde dans l'historique, seulement si connecté
        conv_id = payload.conversation_id
        if user_id:
            if not conv_id:
                conv = Conversation(user_id=user_id, title=question[:60])
                db.add(conv)
                db.commit()
                db.refresh(conv)
                conv_id = conv.id
            db.add(Message(conversation_id=conv_id, role="user", content=question))
            db.add(Message(conversation_id=conv_id, role="assistant", content=result.get("answer", "")))

        db.commit()
        return {
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "query_complexity": result.get("query_complexity", "SIMPLE"),
            "conversation_id": conv_id,
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Erreur /chat")
        raise HTTPException(status_code=500, detail="Erreur interne, réessaie.")