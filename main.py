import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML modularisé - Atelier 2")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--save", action="store_true", help="Save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")

    args = parser.parse_args()

    if args.prepare:
        prepare_data()
        print("Data prepared.")

    if args.train:
        X_train, _, y_train, _ = prepare_data()
        model = train_model(X_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        _, X_test, _, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, X_test, y_test)

    if args.save:
        X_train, _, y_train, _ = prepare_data()
        model = train_model(X_train, y_train)
        save_model(model)

    if args.load:
        load_model()


if __name__ == "__main__":
    main()
