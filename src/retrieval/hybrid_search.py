"""
Recherche BM25 seule (sans vecteur dense).
Changement Render free tier (512 Mo) : le modèle dense MiniLM
(sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, ~120 Mo + onnxruntime)
téléchargé au démarrage faisait planter le conteneur par manque de mémoire (OOM).
Le retriever n'encode plus que la branche sparse BM25 (modèle léger, sans poids neuronaux).

Conséquences :
- Aucune réindexation nécessaire : la collection Qdrant contient déjà les vecteurs
  denses (384 dim) et sparse ; les denses restent simplement inutilisés.
- Perte du matching sémantique (synonymes, paraphrases). Acceptable ici : les
  requêtes réglementaires contiennent surtout des termes exacts (nom de produit,
  numéro AMM, substance active, culture), où BM25 excelle.
- Si le rappel s'avère insuffisant, l'étape suivante est l'expansion de requête
  par le petit LLM Groq (synonymes avant la recherche), pas le retour du dense.
- Le RRF est conservé avec une seule entrée : il renvoie alors le même ordre,
  et la structure d'appel Qdrant déjà éprouvée ne change pas.
- Interface inchangée (classe, méthodes, format de retour) : Orchestrator et
  ReasoningAgent n'ont pas besoin d'être modifiés.
"""

from typing import List, Dict, Any, Optional
from fastembed import SparseTextEmbedding
from qdrant_client.http import models

from src.indexing.qdrant_setup import get_qdrant_client, COLLECTION_NAME


class HybridRetriever:
    def __init__(self, collection_name: str = COLLECTION_NAME):
        self.collection_name = collection_name
        self.client = get_qdrant_client()

        # BM25 seul : pas de modèle dense chargé au démarrage (Render 512 Mo).
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def _build_filter(self, culture: Optional[str] = None,  numero_amm: Optional[str] = None, type_usage: Optional[str] = None):
        must_conditions = []

        if culture:
            must_conditions.append(models.FieldCondition(key="culture", match=models.MatchValue(value=culture.strip().upper())))
        if numero_amm:
            must_conditions.append(models.FieldCondition(key="numero_amm", match=models.MatchValue(value=str(numero_amm).strip())))
        if type_usage:
            must_conditions.append(models.FieldCondition(key="type_usage", match=models.MatchValue(value=type_usage.strip())))
        if not must_conditions:
            return None

        return models.Filter(must=must_conditions)


    
    def search(self, query: str, top_k: int = 5, culture: Optional[str] = None, numero_amm: Optional[str] = None, type_usage: Optional[str] = None) -> List[Dict[str, Any]]:
        # Encodage sparse BM25 seul
        sparse_vec = list(self.sparse_model.embed([query]))[0]

        query_filter = self._build_filter(culture=culture, numero_amm=numero_amm, type_usage=type_usage)

        # Prefetch sparse seul, exécuté côté cluster Qdrant
        prefetch = [
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist()
                ),
                using="sparse",
                filter=query_filter,
                limit=top_k * 2
            )
        ]

        # 1. Demander un pool élargi à Qdrant (ex: 3 fois top_k, min 10)
        fetch_limit = max(top_k * 3, 10)

        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_limit  # On récupère assez de matière pour éliminer les doublons
        )

        retrieved_docs = []
        for point in results.points:
            payload = point.payload or {}
            retrieved_docs.append({
                "id": point.id,
                "score": point.score,
                "nom_produit": payload.get("nom_produit"),
                "numero_amm": payload.get("numero_amm"),
                "culture": payload.get("culture"),
                "type_usage": payload.get("type_usage"),
                "content": payload.get("content"),
                "metadata": payload.get("metadata", {})
            })

        # 2. Déduplication stricte par triplet unique
        seen = set()
        unique_docs = []
        for doc in retrieved_docs:
            key = (doc.get("numero_amm"), doc.get("culture"), doc.get("type_usage"))
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)
            
            # 3. Arrêt dès qu'on a atteint le top_k de documents vraiment uniques
            if len(unique_docs) >= top_k:
                break

        return unique_docs
        

    def close(self):
        if hasattr(self, 'client') and self.client is not None:
            self.client.close()



if __name__ == "__main__":
    retriever = HybridRetriever()


"""
Script to perform a hybrid search with dense and BM25 embeddings.
The search is performed with a strict filter on metadata fields.
Using BM25 for the sparse vector embedding and sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 for the dense embedding.
The search results are ranked using Reciprocal Rank Fusion (RRF) to combine the dense and sparse search results.


from typing import List, Dict, Any, Optional
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client.http import models

from src.indexing.qdrant_setup import get_qdrant_client, COLLECTION_NAME


class HybridRetriever:
    def __init__(self, collection_name: str = COLLECTION_NAME):
        self.collection_name = collection_name
        self.client = get_qdrant_client()

        # Models of embedding (FastEmbed on CPU)
        self.dense_model = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def _build_filter(self, culture: Optional[str] = None,  numero_amm: Optional[str] = None, type_usage: Optional[str] = None):
        must_conditions = []

        if culture:
            must_conditions.append(models.FieldCondition(key="culture", match=models.MatchValue(value=culture.strip().upper())))
        if numero_amm:
            must_conditions.append(models.FieldCondition(key="numero_amm", match=models.MatchValue(value=str(numero_amm).strip())))
        if type_usage:
            must_conditions.append(models.FieldCondition(key="type_usage", match=models.MatchValue(value=type_usage.strip())))
        if not must_conditions:
            return None

        return models.Filter(must=must_conditions)


    
    def search(self, query: str, top_k: int = 5, culture: Optional[str] = None, numero_amm: Optional[str] = None, type_usage: Optional[str] = None) -> List[Dict[str, Any]]:
        # Encodage dense et sparse
        query_dense_text = f"query: {query}"
        dense_vec = list(self.dense_model.embed([query_dense_text]))[0]
        sparse_vec = list(self.sparse_model.embed([query]))[0]

        query_filter = self._build_filter(culture=culture, numero_amm=numero_amm, type_usage=type_usage)

        # Prefetch exécuté en parallèle côté cluster Qdrant
        prefetch = [
            models.Prefetch(
                query=dense_vec.tolist(),
                using="dense",
                filter=query_filter,
                limit=top_k * 2
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist()
                ),
                using="sparse",
                filter=query_filter,
                limit=top_k * 2
            )
        ]

        # 1. Demander un pool élargi à Qdrant (ex: 3 fois top_k, min 10)
        fetch_limit = max(top_k * 3, 10)

        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_limit  # On récupère assez de matière pour éliminer les doublons
        )

        retrieved_docs = []
        for point in results.points:
            payload = point.payload or {}
            retrieved_docs.append({
                "id": point.id,
                "score": point.score,
                "nom_produit": payload.get("nom_produit"),
                "numero_amm": payload.get("numero_amm"),
                "culture": payload.get("culture"),
                "type_usage": payload.get("type_usage"),
                "content": payload.get("content"),
                "metadata": payload.get("metadata", {})
            })

        # 2. Déduplication stricte par triplet unique
        seen = set()
        unique_docs = []
        for doc in retrieved_docs:
            key = (doc.get("numero_amm"), doc.get("culture"), doc.get("type_usage"))
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)
            
            # 3. Arrêt dès qu'on a atteint le top_k de documents vraiment uniques
            if len(unique_docs) >= top_k:
                break

        return unique_docs
        

    def close(self):
        if hasattr(self, 'client') and self.client is not None:
            self.client.close()



if __name__ == "__main__":
    retriever = HybridRetriever()
    """