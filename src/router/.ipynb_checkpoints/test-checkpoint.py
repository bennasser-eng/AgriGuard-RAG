from src.router.router import IntentRouter
from pathlib import Path

import argparse
import configparser
import json
import os
import time
from typing import Any, Dict, List


# --- Config ----
config_path = Path(".config")
if config_path.exists():
    cfg = configparser.ConfigParser()
    cfg.read(config_path)
    if cfg.has_section("qdrant"):
        os.environ["QDRANT_URL"] = cfg.get("qdrant", "QDRANT_URL")
        os.environ["QDRANT_API_KEY"] = cfg.get("qdrant", "QDRANT_API_KEY")
        os.environ["COLLECTION_NAME"] = cfg.get("qdrant", "COLLECTION_NAME")
    
    if cfg.has_section("groq"):
        os.environ["GROQ_API_KEY"] = cfg.get("groq", "GROQ_API_KEY")
    
r = IntentRouter()
for q in [
    "Quelle est la dose de SARACEN DELTA sur blé ?",
    "Compare SARACEN et SARACEN DELTA sur blé et orge",
    "Quel temps fait-il à Lyon ?",
    "Bonjour",
]:
    print(q, "->", r.route(q))