from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Conversation, Message
from backend.auth import get_optional_user_id

router = APIRouter(tags=["conversations"])

@router.get("/conversations")
def list_conversations(request: Request, db: Session = Depends(get_db)):
    user_id = get_optional_user_id(request)
    if not user_id:
        return []
    convs = db.query(Conversation).filter_by(user_id=user_id).order_by(Conversation.created_at.desc()).all()
    return [{"id": c.id, "title": c.title, "created_at": c.created_at} for c in convs]

@router.get("/conversations/{conv_id}")
def get_conversation(conv_id: int, request: Request, db: Session = Depends(get_db)):
    user_id = get_optional_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Connecte-toi pour voir l'historique.")
    conv = db.query(Conversation).filter_by(id=conv_id, user_id=user_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation introuvable.")
    msgs = db.query(Message).filter_by(conversation_id=conv_id).order_by(Message.created_at).all()
    return {"id": conv.id, "title": conv.title, "messages": [{"role": m.role, "content": m.content} for m in msgs]}

@router.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: int, request: Request, db: Session = Depends(get_db)):
    user_id = get_optional_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Connecte-toi.")
    conv = db.query(Conversation).filter_by(id=conv_id, user_id=user_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation introuvable.")
    db.query(Message).filter_by(conversation_id=conv_id).delete()
    db.delete(conv)
    db.commit()
    return {"ok": True}