import requests
import zipfile
import os
import shutil
import io
import pandas as pd
from argparse import ArgumentParser
from config import Raw_path, train_filename, inference_filename, urls


def download_and_extract(urls, extract_to: str):
    
    for url in urls:
        os.makedirs(extract_to, exist_ok=True)
        
        print(f"Downloading data from {url}")
        response = requests.get(url)
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(extract_to)
        print(f"Download and extraction complete. Saved to {extract_to}")

    train = pd.read_csv(f"{extract_to}/{train_filename}/train.csv", index_col=False)
    inference = pd.read_csv(f"{extract_to}/{inference_filename}/inference.csv", index_col=False)

    train.to_csv(f"{extract_to}/train.csv", columns=["review", "sentiment"], index=False)
    inference.to_csv(f"{extract_to}/inference.csv", columns=["review", "sentiment"], index=False)

    try:
        shutil.rmtree(f"{extract_to}/{train_filename}")
        shutil.rmtree(f"{extract_to}/{inference_filename}")
    except PermissionError:
        print("Permission denied. Could not delete temprorary files.")
    except Exception:
        print("Something gone wrong when deleting temprorary files.")

    return extract_to


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument(
        "--extract_to",
        type = str,
        default = Raw_path
    )
    
    args = parser.parse_args()

    download_and_extract(urls=urls, extract_to=args.extract_to)




