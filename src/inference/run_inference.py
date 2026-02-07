import pandas as pd
import joblib
import os
from datetime import datetime
import argparse
from sklearn.metrics import accuracy_score

from config import Output_path, Raw_path
from src.data_prep import prepare_data



def XY_split(df, target=""): # split X and Y based on the target variable
    X = df.drop([target], axis=1)
    Y = df[target]
    return X, Y


def save_results(model_name: str, vectorizer_name: str, normalization: str, acc, predictions):
    os.makedirs(Output_path, exist_ok=True)
    os.makedirs(f"{Output_path}/Predictions", exist_ok=True)

    results_path = os.path.join(Output_path, "inference_experiments.csv")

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
    print(f"Experiments saved to {results_path}")

    predictions.to_csv(f"{Output_path}/Predictions/inference_predictions_{model_name}_{vectorizer_name}_{normalization}.csv", index=False)
    print(f"Predictions saved to {Output_path}/Predictions/inference_predictions_{model_name}_{vectorizer_name}_{normalization}.csv")

    return None



def run(normalization: str, vectorizer_name: str, model_name: str):   # main training function
    try:
        df = pd.read_csv(f"{Raw_path}/inference.csv")
    except FileNotFoundError as e:
        raise RuntimeError(f"File '{Raw_path}/inference.csv' not found. Run data_loader.py first, or check data folder in config.py.") from e

    df = prepare_data(df, normalization = normalization) # data preparation

    X, Y = XY_split(df, "sentiment")

    X = X.iloc[:, 0].values
    
    try:
        vectorizer = joblib.load(f"{Output_path}/vectorizers/{vectorizer_name}_{normalization}.pkl")
    except FileNotFoundError as e:
        raise RuntimeError(f"Vectorizer file not found for this parameters (vectorizer: {vectorizer_name}, normalization: {normalization}). Run training script with the same vectorizer and normalizer first") from e

    try:
        model = joblib.load(f"{Output_path}/models/{model_name}_{vectorizer_name}_{normalization}.pkl")
    except FileNotFoundError as e:
        raise RuntimeError(f"Model file not found for this parameters (vectorizer: {vectorizer_name}, normaliation: {normalization}, model: {model_name}). Run training script with the same parameters first") from e
    
    print(f"Started vectorization using {vectorizer_name}")
    X = vectorizer.transform(X)

    print(f"Started running {model_name} model on the inference dataset.")
    preds = model.predict(X)

    acc = accuracy_score(Y, preds)
    df["predictions"] = preds
    save_results(model_name, vectorizer_name, normalization, acc, df)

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

    run(normalization = args.normalization, vectorizer_name=args.vectorizer, model_name=args.model)