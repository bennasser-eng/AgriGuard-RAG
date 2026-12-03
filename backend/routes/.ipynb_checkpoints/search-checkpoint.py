"""
Recherche seule, sans génération :
renvoie les documents E-Phy trouvés dans Qdrant.
"""

import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from src.Orchestrator import Orchestrator


logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    culture: Optional[str] = None
    numero_amm: Optional[str] = None
    type_usage: Optional[str] = None


def get_orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator


@router.post("/search")
def search(payload: SearchRequest, orchestrator: Orchestrator = Depends(get_orchestrator)):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")

    try:
        results = orchestrator.retriever.search(
            query,
            top_k=payload.top_k,
            culture=payload.culture,
            numero_amm=payload.numero_amm,
            type_usage=payload.type_usage,
        )
        return {"query": query, "results": results, "count": len(results)}

    except HTTPException:
        raise
    except Exception:
        logger.exception("Erreur /search")
        raise HTTPException(status_code=503, detail="Recherche indisponible, réessaie.")