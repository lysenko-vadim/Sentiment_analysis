Raw_path = "Data/raw"
Output_path = "Output/"

train_filename = "final_project_train_dataset"
inference_filename = "final_project_inference_dataset"
urls = [f"https://static.cdn.epam.com/uploads/583f9e4a37492715074c531dbd5abad2/ds/{train_filename}.zip",
            f"https://static.cdn.epam.com/uploads/583f9e4a37492715074c531dbd5abad2/ds/{inference_filename}.zip"]

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


Model_registry = {"Baseline": DummyClassifier(strategy="most_frequent", random_state=42),
                  "LReg": LogisticRegression(max_iter=10000, random_state=42),
                  "NB": MultinomialNB(alpha=1.0),
                  "SVM": LinearSVC()}