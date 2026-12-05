# API Intelligente de Classification Iris (FastAPI • Scikit-learn)

Service REST sécurisé exposant un modèle `RandomForestClassifier` entraîné sur le jeu de données **Iris** (90 % d'accuracy sur jeu de test stratifié 80/20).

**Auteur :** Ayman Temsamani — 5e année Génie Informatique & Réseaux (Data Science & IA), EMSI Tanger.

---

## Fonctionnalités principales

- **Modèle ML reproductible** (`train_model.py`) : découpage stratifié 80/20 (`random_state=42`), matrice de confusion, réentraînement final sur les 150 observations et sauvegarde via `joblib` (`iris_model.pkl`, `model_info.json`).
- **API REST FastAPI** (`main.py`) : documentation Swagger automatique (`/docs`), prédiction unitaire (`/predict`, `/predict-secure`) et prédiction multiple par lot (`/predict/batch`, 1 à 100 observations).
- **Validation stricte Pydantic v2** : rejet automatique (HTTP `422`) des champs manquants, types invalides, champs inconnus ou valeurs hors intervalle `]0, 10]`.
- **Sécurité & limitation de débit** : authentification par en-tête HTTP `X-API-Key` vérifiée en temps constant (`secrets.compare_digest`, HTTP `401` / `503`) et quota **SlowAPI** fixé à **5 requêtes/minute** par adresse IP (HTTP `429`).
- **Interface web de démonstration** (`/demo`) et **suite de 22 tests automatisés Pytest** (`test_api.py`) avec workflow CI GitHub Actions.

---

## Installation et exécution (Windows PowerShell)

```powershell
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
python -m pip install -r requirements.txt

# 3. Entraîner et sauvegarder le modèle
python train_model.py

# 4. Définir une clé API locale (ne jamais versionner de vraie clé)
$env:API_KEY = "ma-cle-api-locale"

# 5. Démarrer le serveur FastAPI
python -m uvicorn main:app --reload
```

- Documentation Swagger : `http://127.0.0.1:8000/docs`
- Interface web `/demo` : `http://127.0.0.1:8000/demo`
- État de santé `/health` : `http://127.0.0.1:8000/health`

---

## Lancer les 22 tests automatisés

```powershell
python -m pytest -v
```

---

## Routes exposées

| Méthode | Route | Description | Clé API |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | Accueil JSON de l'API | Non |
| `GET` | `/health` | État du serveur, du modèle et de SlowAPI | Non |
| `GET` | `/model-info` | Métadonnées et scores d'évaluation du modèle | Non |
| `GET` | `/demo` | Interface web interactive HTML/JS | Non |
| `GET` | `/limited` | Démonstration du quota SlowAPI (5 req/min) | Non |
| `POST` | `/predict` | Prédiction d'une fleur Iris | Oui |
| `POST` | `/predict-secure` | Extension sécurisée avec horodatage et ID | Oui |
| `POST` | `/predict/batch` | Prédiction par lot (1 à 100 fleurs) | Oui |
