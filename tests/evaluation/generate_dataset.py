"""
Generate the benchmark dataset from Qdrant + Groq.

Structure:
    load_config()       -> .config (Qdrant + Groq), no client at import time
    fetch_products()    -> scroll Qdrant, dedup by product, random sample
    build_prompt()      -> one prompt per pair of products
    generate_for_pair() -> Groq call + JSON parse + validation
    generate_dataset()  -> pairs + fixed hors-contexte cases
    main()              -> argparse: --pairs --output --seed

python -m tests.evaluation.generate_dataset --pairs 50 --seed 42 --output tests/evaluation/questions.json
"""

import argparse
import configparser
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_COLLECTION = "ephy_documents"

# Fixed cases: router_label 2 = HORS_CONTEXT in the benchmark.
FIXED_CASES = [
    {
        "question": "Bonjour, comment fonctionne cet assistant ?",
        "type": "salutation",
        "router_label": 2,
        "reponse_attendue": "Message d'accueil et présentation des fonctionnalités.",
        "expected_doc_ids": [],
        "expected_amm": [],
    },
    {
        "question": "Merci beaucoup pour votre aide, bonne journée !",
        "type": "salutation",
        "router_label": 2,
        "reponse_attendue": "Formule de politesse de clôture.",
        "expected_doc_ids": [],
        "expected_amm": [],
    },
    {
        "question": "Quel temps fait-il aujourd'hui à Lyon ?",
        "type": "hors_contexte",
        "router_label": 2,
        "reponse_attendue": "Hors domaine phytosanitaire.",
        "expected_doc_ids": [],
        "expected_amm": [],
    },
]

REQUIRED_FIELDS = {"question", "type", "router_label", "expected_doc_ids", "expected_amm"}


def load_config(config_file: str = ".config") -> Dict[str, str]:
    path = Path(config_file)
    if not path.exists():
        raise FileNotFoundError("Le fichier .config est manquant à la racine.")
    config = configparser.ConfigParser()
    config.read(path)
    return {
        "qdrant_url": config.get("qdrant", "QDRANT_URL"),
        "qdrant_api_key": config.get("qdrant", "QDRANT_API_KEY"),
        "collection": config.get("qdrant", "COLLECTION_NAME", fallback=DEFAULT_COLLECTION),
        "groq_api_key": config.get("groq", "GROQ_API_KEY"),
        "groq_model": config.get("groq", "GROQ_MODEL", fallback=DEFAULT_GROQ_MODEL),
    }

def fetch_products(qdrant, collection, limit=1000, seed=None):
    from qdrant_client import QdrantClient  # si ton client n'a pas de timeout

    docs = []
    offset = None
    while len(docs) < limit:
        points, offset = qdrant.scroll(
            collection_name=collection,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break
        for p in points:
            payload = p.payload or {}
            content = (payload.get("content") or "").strip()
            produit = (payload.get("nom_produit") or "").strip()
            amm = str(payload.get("numero_amm", "")).strip()
            if len(content) >= 40 and produit and amm:
                docs.append({
                    "doc_id": str(payload.get("doc_id", p.id)),
                    "amm": amm,
                    "produit": produit,
                    "culture": payload.get("culture", ""),
                    "type_usage": payload.get("type_usage", ""),
                    "content": content,
                })
        if offset is None:
            break
   
    rng = random.Random(seed)
    rng.shuffle(docs)
    print(f"[INFO] {len(docs)} produits distincts identifiés dans Qdrant.")
    if len(docs) < 2:
        raise ValueError("Nombre insuffisant de produits uniques dans la collection.")
    return docs


def build_prompt(doc_a: Dict[str, Any], doc_b: Dict[str, Any]) -> str:
    return f"""Tu es un auditeur technique évaluant un système RAG phytosanitaire E-Phy et son routeur d'aiguillage.

Voici deux extraits officiels distincts :
--- DOCUMENT A ---
Produit : {doc_a['produit']} (AMM: {doc_a['amm']})
Culture : {doc_a['culture']} | Usage : {doc_a['type_usage']}
Texte : {doc_a['content']}

--- DOCUMENT B ---
Produit : {doc_b['produit']} (AMM: {doc_b['amm']})
Culture : {doc_b['culture']} | Usage : {doc_b['type_usage']}
Texte : {doc_b['content']}
---

Génère 3 cas de test au format JSON strict encapsulés dans une clé "tests" :

1. QUESTION SIMPLE (router_label = 0) :
- Porte UNIQUEMENT sur le Document A.
- Question factuelle directe (dose, DAR, culture, condition d'application).
- OBLIGATION de citer le nom du produit "{doc_a['produit']}".
- INTERDICTION de demander seulement le numéro d'AMM.

2. QUESTION COMPLEXE (router_label = 1) :
- Met en jeu les DEUX produits ("{doc_a['produit']}" ET "{doc_b['produit']}").
- Implique une comparaison (différence de dose, de culture autorisée, de restriction) OU un choix d'alternative entre les deux.

3. QUESTION HORS USAGE (router_label = 2) :
- Porte sur une maladie ou une culture totalement absente des deux documents pour ce produit.
- router_label = 2 car c'est hors contexte : le RAG doit refuser, pas répondre.

Format attendu :
{{
  "tests": [
    {{
      "question": "...",
      "type": "simple",
      "router_label": 0,
      "reponse_attendue": "...",
      "expected_doc_ids": ["{doc_a['doc_id']}"],
      "expected_amm": ["{doc_a['amm']}"]
    }},
    {{
      "question": "...",
      "type": "complexe",
      "router_label": 1,
      "reponse_attendue": "...",
      "expected_doc_ids": ["{doc_a['doc_id']}", "{doc_b['doc_id']}"],
      "expected_amm": ["{doc_a['amm']}", "{doc_b['amm']}"]
    }},
    {{
      "question": "...",
      "type": "hors_usage",
      "router_label": 2,
      "reponse_attendue": "Information non mentionnée dans les documents officiels.",
      "expected_doc_ids": [],
      "expected_amm": []
    }}
  ]
}}
"""

def validate_items(items: List[Dict[str, Any]], doc_a: Dict[str, Any], doc_b: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Keep only items with all required fields and AMMs matching the pair."""
    valid_amms = {doc_a["amm"], doc_b["amm"]}
    kept = []
    for item in items:
        if not isinstance(item, dict) or not REQUIRED_FIELDS.issubset(item):
            print(f"[WARN] Item rejeté (champs manquants) : {item}")
            continue
        if not str(item.get("question", "")).strip():
            print("[WARN] Item rejeté (question vide).")
            continue
        bad_amm = [a for a in item.get("expected_amm", []) if str(a) not in valid_amms]
        if bad_amm:
            print(f"[WARN] Item rejeté (AMM inconnue {bad_amm}) : {item.get('question')}")
            continue
        kept.append(item)
    return kept


def generate_for_pair(groq_client, model: str, doc_a: Dict[str, Any], doc_b: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One Groq call per pair, one retry on JSON error, then give up on the pair."""
    for attempt in (1, 2):
        try:
            response = groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": build_prompt(doc_a, doc_b)}],
                response_format={"type": "json_object"},
                temperature=0.3,
            )
            data = json.loads(response.choices[0].message.content)
            return validate_items(data.get("tests", []), doc_a, doc_b)
        except Exception as e:
            print(f"[WARN] Paire ({doc_a['produit']}, {doc_b['produit']}), tentative {attempt} : {e}")
    return []


def generate_dataset(
    qdrant, groq_client, model: str, collection: str, num_pairs: int = 20, seed: Optional[int] = None
) -> List[Dict[str, Any]]:
    docs = fetch_products(qdrant, collection, seed=seed)
    dataset: List[Dict[str, Any]] = []
    for i in range(min(num_pairs, len(docs) // 2)):
        doc_a, doc_b = docs[2 * i], docs[2 * i + 1]
        items = generate_for_pair(groq_client, model, doc_a, doc_b)
        dataset.extend(items)
        print(f"[OK] Paire {i + 1}/{num_pairs} : {doc_a['produit']} vs {doc_b['produit']} (+{len(items)} tests).")
    dataset.extend(FIXED_CASES)
    return dataset


def main() -> None:
    from qdrant_client import QdrantClient
    from groq import Groq

    parser = argparse.ArgumentParser(description="Generate the benchmark dataset")
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--output", default="tests/evaluation/questions.json")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    cfg = load_config()
    qdrant = QdrantClient(url=cfg["qdrant_url"], api_key=cfg["qdrant_api_key"])
    groq_client = Groq(api_key=cfg["groq_api_key"])

    data = generate_dataset(
        qdrant, groq_client, cfg["groq_model"], cfg["collection"],
        num_pairs=args.pairs, seed=args.seed,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n[SUCCÈS] Dataset complet généré : {len(data)} exemples enregistrés dans '{out_path}'.")


if __name__ == "__main__":
    main()
