import os
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
from datetime import datetime
from config import Raw_path, Output_path, Model_registry
from src.data_prep import prepare_data, BagOfWords, TFIDF


def XY_split(df, target=""): # split X and Y based on the target variable
    X = df.drop([target], axis=1)
    Y = df[target]
    return X, Y


def save_results(model_name: str, vectorizer_name: str, normalization: str, vectorizer, acc, model):
    os.makedirs(Output_path, exist_ok=True)
    os.makedirs(f"{Output_path}/models", exist_ok=True)
    os.makedirs(f"{Output_path}/vectorizers", exist_ok=True)

    results_path = os.path.join(Output_path, "train_experiments.csv")

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "vectorizer": vectorizer_name,
        "normalization": normalization,
        "accuracy": acc
    }

    if os.path.exists(results_path):
        df = pd.read_csv(results_path)
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])

    df.to_csv(results_path, index=False)

    # Save artifacts
    model_filename = f"{model_name}_{vectorizer_name}_{normalization}.pkl"
    vectorizer_filename = f"{vectorizer_name}_{normalization}.pkl"

    joblib.dump(model, f"{Output_path}/models/{model_filename}")
    joblib.dump(vectorizer, f"{Output_path}/vectorizers/{vectorizer_filename}")

    print(f"Saved results and artifacts for {model_name}")

    return None


def train(normalization: str, vectorizer_name: str, model_name: str):   # main training function
    if not os.path.exists(f"{Raw_path}/train.csv"):
        print(f"Failed to find data in {Raw_path}/train.csv. Attempting download")
        try:
            from config import urls
            from data_loader import download_and_extract
            download_and_extract(urls, Raw_path)
        except Exception as e:
            raise RuntimeError("Faled to download the data. Exiting.")

    try:
        df = pd.read_csv(f"{Raw_path}/train.csv")
    except FileNotFoundError as e:
        raise RuntimeError(f"File '{Raw_path}/train.csv' not found. Run data_loader.py first, or check data folder in config.py.") from e

    df = prepare_data(df, normalization = normalization) # data preparation

    train, test = train_test_split(df, train_size=0.8, random_state=42)
    X_train, Y_train = XY_split(train, "sentiment")
    X_test, Y_test = XY_split(test, "sentiment")

    X_train = X_train.iloc[:, 0].values
    X_test = X_test.iloc[:, 0].values

    print(f"Started vectorization using {vectorizer_name}")
    if vectorizer_name == "Bag_of_words":
        X_train, X_test, vectorizer = BagOfWords(X_train, X_test)

    elif vectorizer_name == "TF-IDF":
        X_train, X_test, vectorizer = TFIDF(X_train, X_test)

    try:
        model = Model_registry[model_name]
    except KeyError as e:
        raise RuntimeError("Something gone wrong. Check model name or Model_registry in config.py") from e

    print(f"Finished. Starting training {model_name} model")
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(Y_test, preds)
    save_results(model_name, vectorizer_name, normalization, vectorizer, acc, model)

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--normalization",
        help = "Apply stemming or lemmatization. Possible options: 'lemm', 'stem'",
        type = str,
        default = "lemm",
        choices = ["lemm", "stem"]
    )

    parser.add_argument(
        "--vectorizer",
        help = "What vectorizer to use. Possible option: 'Bag_of_words', 'TF-IDF'",
        type = str,
        choices = ["Bag_of_words", "TF-IDF"],
        default = "TF-IDF"
    )

    parser.add_argument(
        "--model",
        help = "What model shall be used. Possbiel options: 'Baseline', 'LReg', 'NB', 'SVM'",
        type = str,
        choices = ["Baseline", "LReg", "NB", "SVM"],
        default = "LReg"
    )
    args = parser.parse_args()

    train(normalization = args.normalization, vectorizer_name=args.vectorizer, model_name=args.model)