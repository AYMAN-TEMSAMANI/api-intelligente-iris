"""
API REST Intelligente de Classification Iris.
FastAPI • Pydantic v2 • Scikit-learn • X-API-Key • SlowAPI (5 req/min)
Auteur : Ayman Temsamani — EMSI Tanger
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
from typing import Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from train_model import FEATURE_NAMES, INFO_PATH, MODEL_PATH, MODEL_VERSION, train_and_save

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CLASSES = ["setosa", "versicolor", "virginica"]

# État global du modèle
model_store: Dict[str, object] = {
    "model": None,
    "info": None,
}


def load_or_train_model() -> None:
    """Charge le modèle sauvegardé ou l'entraîne automatiquement s'il est absent."""
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        train_and_save(verbose=False)
    try:
        model_store["model"] = joblib.load(MODEL_PATH)
    except Exception:
        # En cas d'incompatibilité de version Scikit-learn, réentraînement propre
        train_and_save(verbose=False)
        model_store["model"] = joblib.load(MODEL_PATH)

    with open(INFO_PATH, "r", encoding="utf-8") as f:
        model_store["info"] = json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_or_train_model()
    yield


# Limiteur de débit SlowAPI (5 requêtes par minute et par adresse IP)
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="API Intelligente Iris — Ayman Temsamani",
    description=(
        "Service REST FastAPI de classification multi-classes du jeu de données Iris "
        "(RandomForest • Pydantic v2 • Protection X-API-Key • Limitation de débit SlowAPI)."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Authentification par clé API via en-tête HTTP X-API-Key
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(x_api_key: Optional[str] = Security(api_key_header)) -> str:
    """Vérifie la clé API transmise dans l'en-tête HTTP X-API-Key."""
    expected_key = os.getenv("API_KEY")
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Configuration serveur incomplète : la variable d'environnement API_KEY n'est pas définie.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé API invalide ou manquante (en-tête X-API-Key requis).",
        )
    return x_api_key


# ------------------------------------------------------------------
# Schémas de validation Pydantic v2
# ------------------------------------------------------------------
class IrisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sepal_length: float = Field(gt=0, le=10, strict=True, description="Longueur du sépale en cm (0 < x <= 10)")
    sepal_width: float = Field(gt=0, le=10, strict=True, description="Largeur du sépale en cm (0 < x <= 10)")
    petal_length: float = Field(gt=0, le=10, strict=True, description="Longueur du pétale en cm (0 < x <= 10)")
    petal_width: float = Field(gt=0, le=10, strict=True, description="Largeur du pétale en cm (0 < x <= 10)")


class IrisBatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flowers: List[IrisInput] = Field(
        min_length=1,
        max_length=100,
        description="Liste de 1 à 100 observations Iris à classifier.",
    )


def _predict_single_df(df: pd.DataFrame) -> Dict[str, object]:
    """Calcule la prédiction, le score de confiance et les probabilités pour un DataFrame d'une ligne."""
    if model_store["model"] is None:
        load_or_train_model()

    clf = model_store["model"]
    pred_idx = int(clf.predict(df)[0])
    proba = clf.predict_proba(df)[0]
    probabilities = {CLASSES[i]: round(float(proba[i]), 4) for i in range(len(CLASSES))}
    confidence = round(float(np.max(proba)), 4)

    return {
        "prediction": CLASSES[pred_idx],
        "confidence": confidence,
        "probabilities": probabilities,
    }


# ------------------------------------------------------------------
# Routes publiques
# ------------------------------------------------------------------
@app.get("/", summary="Accueil JSON de l'API")
async def root():
    return {
        "service": "API Intelligente de Classification Iris",
        "author": "Ayman Temsamani",
        "version": MODEL_VERSION,
        "documentation": "/docs",
        "demo": "/demo",
        "health": "/health",
        "status": "online",
    }


@app.get("/health", summary="État de santé du serveur, modèle chargé et limiteur SlowAPI")
async def health():
    if model_store["model"] is None:
        load_or_train_model()
    return {
        "status": "ok",
        "model_loaded": model_store["model"] is not None,
        "model_version": MODEL_VERSION,
        "rate_limiter": "SlowAPI",
        "rate_limit": "5/minute",
    }


@app.get("/model-info", summary="Métadonnées du modèle RandomForest (version, accuracy, features)")
async def model_info():
    if model_store["info"] is None:
        load_or_train_model()
    return model_store["info"]


@app.get("/demo", summary="Interface web interactive de prédiction", include_in_schema=True)
async def demo():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Interface de démonstration introuvable.")
    return FileResponse(str(index_path))


@app.get("/limited", summary="Démonstration de la limitation de débit (5 req/min)")
@limiter.limit("5/minute")
async def limited_endpoint(request: Request):
    return {
        "status": "ok",
        "message": "Requête autorisée dans la limite du quota (5 requêtes par minute).",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ------------------------------------------------------------------
# Routes protégées par clé API (X-API-Key) + SlowAPI (5/minute)
# ------------------------------------------------------------------
@app.post("/predict", summary="Prédiction d'une fleur Iris (protégée par X-API-Key & SlowAPI 5/min)")
@limiter.limit("5/minute")
async def predict(
    request: Request,
    flower: IrisInput,
    _api_key: str = Depends(verify_api_key),
):
    df = pd.DataFrame([flower.model_dump()], columns=FEATURE_NAMES)
    result = _predict_single_df(df)
    return {
        **result,
        "model_version": MODEL_VERSION,
        "request_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "success",
    }


@app.post("/predict-secure", summary="Extension de prédiction sécurisée avec journalisation")
@limiter.limit("5/minute")
async def predict_secure(
    request: Request,
    flower: IrisInput,
    _api_key: str = Depends(verify_api_key),
):
    df = pd.DataFrame([flower.model_dump()], columns=FEATURE_NAMES)
    result = _predict_single_df(df)
    return {
        **result,
        "authenticated": True,
        "security_scheme": "X-API-Key (constant-time compare_digest)",
        "model_version": MODEL_VERSION,
        "request_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "success",
    }


@app.post("/predict/batch", summary="Prédiction multiple par lot (1 à 100 observations)")
@limiter.limit("5/minute")
async def predict_batch(
    request: Request,
    batch: IrisBatchInput,
    _api_key: str = Depends(verify_api_key),
):
    if model_store["model"] is None:
        load_or_train_model()

    clf = model_store["model"]
    rows = [item.model_dump() for item in batch.flowers]
    df = pd.DataFrame(rows, columns=FEATURE_NAMES)

    preds_idx = clf.predict(df)
    probas = clf.predict_proba(df)

    results = []
    predictions_list = []
    confidences_list = []

    for i, (p_idx, p_vec) in enumerate(zip(preds_idx, probas)):
        species = CLASSES[int(p_idx)]
        conf = round(float(np.max(p_vec)), 4)
        prob_dict = {CLASSES[j]: round(float(p_vec[j]), 4) for j in range(len(CLASSES))}
        predictions_list.append(species)
        confidences_list.append(conf)
        results.append(
            {
                "index": i,
                "prediction": species,
                "confidence": conf,
                "probabilities": prob_dict,
            }
        )

    return {
        "count": len(results),
        "predictions": predictions_list,
        "confidences": confidences_list,
        "results": results,
        "model_version": MODEL_VERSION,
        "batch_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "success",
    }
