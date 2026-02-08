# EPAM Final Project
Binary sentiment classification of movie reviews (positive / negative)

---

# DS part
## Problem Description
The task is binary sentiment classification of movie reviews.  
The goal is to achieve **at least 85% accuracy** on the inference dataset.

---

## Exploratory Data Analysis (EDA)
- Dataset contains **50,000 movie reviews** - 40,000 in train dataset and 10,000 in inference dataset
- Reviews vary significantly in length
- Target variable is balanced (positive / negative)

---


## Text preprocessing
**Note:** All the default values are chosen based on the best result for inference dataset.

Preprocessing steps applied:
   1. Cleaning URLs.
      No URLs where found in the training dataset, nevertheless this step is done for robustness.
   2. Converting all the text to lowercase.
   3. Cleaning special symbols
      (e.g. anything that is not a-z letters and spaces).
   4. Tokenization.
      Converting text into tokens using nltk.tokenize.
   5. Cleaning stopwords.
      Removing all non-informative words using nltk.corpus.stopwords, ("no" token is removed from the stopwords set - it can be important for sentiment analysis)
   6. Normalization.
      Applying lemmatization or stemming depending on user input. Default is Lemmatization.
   7. Noise removal.
      All the tokens with length <= 2 are removed from the dataset (except for "no" token).
   8. Target variable int encoding (1 for positive and 0 for negative)

---

## Modeling

### Models tested:
- **Baseline model (DummyClassifier)**
  Prediction based on the most frequent class in the train dataset.
  Inference accuracy: **0.50 (50%)**

- **Logistic regression**
  Simple linear classifier.
  Highest inference accuracy (different based on normalization and vectorization): **0.8946 (89.46 %)**

- **Naive Bayes**
  Fast probabilistic model.
  Highest inference accuracy: **0.8805 (88.05 %)**

- **Linear Support Vector Machine (SVM)**
  Strong model with sparse text features.
  Highest inference accuracy: **0.9002 (90.02 %)**

### Best model:
**LinearSVM + Lemmatization + TF-IDF**, chosen due to the highest accuracy

---

## Business Value
The model can be used to:
- Monitor customer sentiment automatically
- Automate review moderation
- Track brand reputation
- Support product development decisions

---

# MLE part

## Project structure:
```text

epam_final_project/
|
|-- Data/                   # Raw data (generated, not committed)
|-- Output/                 # Models, metrics, predictions (generated)
|-- Notebooks/
|   |-- Notebook.ipynb      # *For reviewers* a notebook containing some of the project's code, reasoning behind most decisions and conclusions
|
|-- config.py               # Global configuration variables
|-- requirements.txt
|
|-- src/
|   |-- data_loader.py      # Downloads datasets and saves them locally
|   |-- data_prep.py        # Text preprocessing and vectorization utilities
|   |
|   |-- train/
|   |   |-- train.py        # Training script
|   |   |-- Dockerfile      # Dockerfile for training
|   |
|   |-- inference/
|       |-- run_inference.py # Inference script
|       |-- Dockerfile       # Dockerfile for inference
|
|-- README.md
```

---

## Training with Docker

All the commands must be ran in the project root directory (e.g. /epam_final_project)

**Build image:**

`docker build -t sentiment_train -f src/train/Dockerfile .`


**Run training using Docker:**

`docker run -v "%cd%/Output:/app/Output" -v "%cd%/Data:/app/Data" sentiment_train`

This will create Data folder with all the raw data, create and train the model, save the models, vectorizer and metrics to the Output folder.

---

Built docker image also supports this parameters:

--model - possible options: ["Baseline", "LReg", "NB", "SVM"]. Default: "SVM"

--normalization - possible options: ["lemm", "stem"]. Default: "lemm"

--vectorizer - possible options: ["BOW, TF-IDF"]. Default: "TF-IDF"


## Inference with Docker
All the commands must be ran in the project root directory (e.g. /epam_final_project)

**Build image:**

`docker build -t sentiment_inference -f src/inference/Dockerfile .`


**Run training using Docker:**

`docker run -v "%cd%/Output:/app/Output" -v "%cd%/Data:/app/Data" sentiment_inference`

This will load inference data from Data folder, load the model and vectorizer specified and save the metrics and predictions to the Output folder.

---

Built docker image also supports this parameters:

--model - possible options: ["Baseline", "LReg", "NB", "SVM"]. Default: "SVM"

--normalization - possible options: ["lemm", "stem"]. Default: "lemm"

--vectorizer - possible options: ["BOW, TF-IDF"]. Default: "TF-IDF"


# Outputs

Output/models contains all the trained models created when running train.py (or Docker image). The models are saved as "{MODEL_NAME}-{VECTORIZER}-{NORMALIZATION}.pkl".

Output/predictions contains all the csv files created when running run_inference.py (or Docker image). The predictionso are saved as "inference_predictions-{MODEL_NAME}-{VECTORIZER}-{NORMALIZATION}.csv".

Output/vectorizers contains all the trained vectorizers created when running train.py (or Docker imiage).

Output/train_expermients.csv contains metrics from all the experiments on test dataset in one csv table.

Output/inference_experiments.csv contains metrics from all the experiments on inference dataset in one csv table.




