"""Pipeline ML modulaire : prédiction du churn client (Churn_Modelling.csv)."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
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


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, nettoie, encode et sépare en train/test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)

    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    df = df.drop_duplicates()
    df = df.dropna()

    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=COLUMNS_TO_DROP)

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : accuracy, matrice de confusion, rapport de classification.

    Returns:
        dict: {"accuracy", "confusion_matrix", "report"}
    """
    y_pred = model.predict(x_test)
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }
    print(f"Accuracy : {results['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :\n", results["confusion_matrix"])
    print(results["report"])
    return results


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return model


def predict(model, features):
    """Prédit le churn d'un client.

    Args:
        model: modèle entraîné.
        features (dict): valeurs des 9 variables (voir FEATURES).

    Returns:
        int: 1 si le client risque de partir, 0 sinon.
    """
    missing = [name for name in FEATURES if name not in features]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}")
    df = pd.DataFrame([features], columns=FEATURES)
    return int(model.predict(df)[0])
