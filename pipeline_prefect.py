"""Pipeline Prefect : orchestration des étapes de code et de ML."""

import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

# Les étapes qualité/sécurité ne ciblent que ces fichiers (rapide).
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
# URL du repo git distant (variable d'environnement GIT_REPO_URL ou valeur ci-dessous).
REPO_URL = os.environ.get(
    "GIT_REPO_URL", "https://github.com/VOTRE_USER/ml_project.git"
)
REPO_DIR = "projet_clone"
DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

# Exemple de client (celui du notebook) pour la prédiction.
SAMPLE_CLIENT = {
    "CreditScore": 850,
    "Gender": 0,
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
}


def run_cmd(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


# ----------------------------- TASKS : code ------------------------------
@task(name="Récupérer le projet (git)")
def fetch_project(repo_url=REPO_URL, target=REPO_DIR):
    """Met à jour le projet (git pull) s'il est déjà un repo, sinon le clone."""
    if os.path.isdir(".git"):
        run_cmd(["git", "pull"])
    elif os.path.isdir(os.path.join(target, ".git")):
        run_cmd(["git", "-C", target, "pull"])
    else:
        run_cmd(["git", "clone", repo_url, target])


@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run_cmd(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=100",
            "--extend-ignore=E203",
            *CODE_FILES,
        ]
    )


@task(name="Sécurité du code (bandit)")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *CODE_FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "tests"])


@task(name="Lancer l'API (FastAPI)")
def start_api(host="127.0.0.1", port=8000):
    """Démarre l'API avec uvicorn (Ctrl+C pour l'arrêter)."""
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    print("$", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)  # nosec B603
    except KeyboardInterrupt:
        print("API arrêtée.")


# ----------------------------- TASKS : ML --------------------------------
@task(name="Préparation des données")
def prepare_data_task(csv_path=DATA_PATH):
    return prepare_data(csv_path)


@task(name="Entraînement du modèle")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model, path=MODEL_PATH):
    save_model(model, path)


@task(name="Charger le modèle")
def load_model_task(path=MODEL_PATH):
    return load_model(path)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task(model, client=None):
    prediction = predict(model, client or SAMPLE_CLIENT)
    print("Prédiction (1 = client perdu, 0 = client conservé) :", prediction)
    return prediction


# ------------------------------- FLOWS -----------------------------------
@flow(name="fetch")
def fetch_flow():
    fetch_project()


@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)
    predict_task(model)


@flow(name="api")
def api_flow():
    start_api()


@flow(name="all")
def all_flow():
    fetch_project()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)
    predict_task(model)


FLOWS = {
    "fetch": fetch_flow,
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "api": api_flow,
    "all": all_flow,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
