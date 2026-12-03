import pytest

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

X_TOY = [[0], [1], [0], [1]]
Y_TOY = [0, 1, 0, 1]


@pytest.fixture(scope="module")
def data():
    return prepare_data()


# ---------- prepare_data ----------
def test_prepare_data_normal(data):
    X_train, X_test, y_train, y_test = data
    total = X_train.shape[0] + X_test.shape[0]
    assert abs(X_test.shape[0] / total - 0.2) < 0.01
    assert X_train.shape[1] == X_test.shape[1]
    assert set(y_train.unique()) == {0, 1}


def test_prepare_data_limit_test_size():
    X_train, X_test, _, _ = prepare_data(test_size=0.5)
    assert abs(X_test.shape[0] - X_train.shape[0]) <= 1


def test_prepare_data_invalid_test_size():
    with pytest.raises(ValueError):
        prepare_data(test_size=1.5)


# ---------- train_model ----------
def test_train_model_normal():
    model = train_model(X_TOY, Y_TOY)
    assert model.predict([[1]])[0] == 1


def test_train_model_limit_empty_data():
    with pytest.raises(ValueError):
        train_model([], [])


def test_train_model_respects_max_depth():
    assert train_model(X_TOY, Y_TOY, max_depth=1).get_depth() <= 1


# ---------- evaluate_model ----------
def test_evaluate_model_normal():
    model = train_model(X_TOY, Y_TOY)
    assert evaluate_model(model, X_TOY, Y_TOY) == 1.0


def test_evaluate_model_limit_size_mismatch():
    model = train_model(X_TOY, Y_TOY)
    with pytest.raises(ValueError):
        evaluate_model(model, [[0], [1]], [0, 1, 1])


# ---------- save_model ----------
def test_save_model_normal(tmp_path):
    path = tmp_path / "m.joblib"
    save_model(train_model(X_TOY, Y_TOY), str(path))
    assert path.exists()


def test_save_model_limit_bad_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        save_model(train_model(X_TOY, Y_TOY), str(tmp_path / "nope" / "m.joblib"))


# ---------- load_model ----------
def test_load_model_normal(tmp_path):
    path = tmp_path / "m.joblib"
    save_model(train_model(X_TOY, Y_TOY), str(path))
    assert load_model(str(path)).predict([[1]])[0] == 1


def test_load_model_limit_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))
