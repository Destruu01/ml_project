"""Pipeline Prefect : orchestration des étapes de code et de ML."""

import argparse
import subprocess  # nosec B404
import sys

import pandas as pd
from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# Les étapes qualité/sécurité ne ciblent que ces fichiers (rapide).
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

# Exemple de client (celui du notebook) pour la prédiction.
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
SAMPLE_CLIENT = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]


def run_cmd(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


# ----------------------------- TASKS : code ------------------------------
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
    client = pd.DataFrame(client or SAMPLE_CLIENT, columns=FEATURES)
    prediction = int(model.predict(client)[0])
    print("Prédiction (1 = client perdu, 0 = client conservé) :", prediction)
    return prediction


# ------------------------------- FLOWS -----------------------------------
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


@flow(name="all")
def all_flow():
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)
    predict_task(model)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "all": all_flow,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
