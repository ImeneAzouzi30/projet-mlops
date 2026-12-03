import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

PROJECT_DIR = Path(__file__).resolve().parent
REPO_URL = os.getenv(
    "PROJECT_REPO_URL", "https://github.com/ImeneAzouzi30/projet-mlops.git"
)
# Qualité et sécurité : uniquement nos 3 fichiers
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run(cmd):
    subprocess.run(cmd, check=True, cwd=PROJECT_DIR)


# ---------- Tasks : code ----------
@task
def sync_repo():
    if (PROJECT_DIR / ".git").exists():
        run(["git", "pull", "--ff-only"])
    else:
        run(["git", "clone", REPO_URL, str(PROJECT_DIR / "repo_clone")])


@task
def install_dependencies():
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task
def format_code():
    run([sys.executable, "-m", "black", *FILES])


@task
def check_quality():
    run([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task
def check_security():
    run([sys.executable, "-m", "bandit", "-ll", "-q", *FILES])


@task
def run_tests():
    run([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


@task
def clean_files():
    for name in ("model.joblib", "preprocessor.joblib"):
        (PROJECT_DIR / name).unlink(missing_ok=True)
    for folder in ("__pycache__", ".pytest_cache"):
        shutil.rmtree(PROJECT_DIR / folder, ignore_errors=True)


# ---------- Tasks : data / modèle ----------
@task
def prepare_task():
    return prepare_data()


@task
def train_task(X_train, y_train):
    return train_model(X_train, y_train)


@task
def save_task(model):
    save_model(model)


@task
def load_task():
    return load_model()


@task
def evaluate_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task
def predict_task(model, X_test):
    preds = model.predict(X_test[:5])
    print(f"Predictions (5 premiers): {preds}")
    return preds


# ---------- Flows ----------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="clean")
def clean_flow():
    clean_files()


@flow(name="code")
def code_flow():
    sync_repo()  # première étape : récupérer le projet
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    _, X_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, X_test, y_test)
    predict_task(model, X_test)


@flow(name="predict")
def predict_flow():
    _, X_test, _, _ = prepare_task()
    model = load_task()
    predict_task(model, X_test)


@flow(name="all")
def all_flow():
    code_flow()  # commence par sync_repo, puis contrôle du code
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    evaluate_task(model, X_test, y_test)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=list(FLOWS), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
