import json, time
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.routes.ask import ChatRequest, get_orchestrator
from backend.database import get_db
from backend.models import DailyUsage, Conversation, Message
from backend.auth import get_optional_user_id
from datetime import date
from src.Orchestrator import Orchestrator

router = APIRouter(tags=["stream"])

@router.post("/ask/stream")
def ask_stream(request: Request, payload: ChatRequest, orchestrator: Orchestrator = Depends(get_orchestrator), db: Session = Depends(get_db)):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    # Même limite que /ask, avant Groq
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

    def generate():
        filters = payload.filters or {}
        result = orchestrator.answer(
            question,
            top_k=payload.top_k,
            culture=filters.get("culture"),
            numero_amm=filters.get("numero_amm"),
            type_usage=filters.get("type_usage"),
        )
        answer = result.get("answer", "")
        # On envoie la réponse par petits morceaux
        for i in range(0, len(answer), 50):
            yield f"data: {json.dumps({'chunk': answer[i:i+50]})}\n\n"
            time.sleep(0.001)
        
        # Sauvegarde + fin
        usage.count += 1
        conv_id = payload.conversation_id
        if user_id:
            if not conv_id:
                conv = Conversation(user_id=user_id, title=question[:60])
                db.add(conv)
                db.commit()
                db.refresh(conv)
                conv_id = conv.id
            db.add(Message(conversation_id=conv_id, role="user", content=question))
            db.add(Message(conversation_id=conv_id, role="assistant", content=answer))
        db.commit()
        yield f"data: {json.dumps({'done': True, 'sources': result.get('sources', []), 'query_complexity': result.get('query_complexity', 'SIMPLE'), 'conversation_id': conv_id})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")