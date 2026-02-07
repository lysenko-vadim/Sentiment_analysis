# epam_final_project
Binary sentiment classification of movie reviews

## DS part
# Problem
The task is binary sentiment classification of movie reviews (positive/negative). The goal is to achieve at least 85% accuracy.

# Explarotary data analysis

Dataset contains 50000

Reviews vary significantly in length


# Text preprocessing
Note: All the default values are chosen based on the best result for inference dataset.

Steps applied:
   1. Cleaning URLs. None where found in the training dataset, nevertheless this step is done just in case.
   2. Converting all the text to lowercase.
   3. Cleaning special symbols (e.g. anything that is not a-z letters and spaces).
   4. Tokenizing. Converting text into tokens using nltk.tokenize.
   5. Cleaning stopwords. Removing all non-informative words using nltk.corpus.stopwords, ("no" token is removed from the stopwords set - it can be important for sentiment analysis)
   6. Normalization. Applying lemmatization or stemming depending on user input. Default is Lemmatization.
   7. Cleaning noise. All the tokens with length <= 2 are removed from the dataset (except for "no" token).
   8. Converting target variable to int (1 for positive and 0 for negative)

# Modeling
Models tested:
Baseline model - prediction based on the most frequent class in the train dataset. Inference accuracy: 0.5

Logistic regression - a simple linear model. Highest inference accuracy (different based on normalization and vectorization): 0.8946 (89.46 %)

Naive Bayes - fast, probabilistic model. Highest inference accuracy: 0.8805 (88.05 %)

Linear Support Vector Machine - Strong model with sparse text features. Highest inference accuracy: 0.9002 (90.02 %)

Best model:
LinearSVM + Lemmatization + TF-IDF - chose due to the highest accuracy

# Business value

The model can be used to:

Monitor customer sentiment automatically

Automate review moderation

Track brands reputation

Sipport decision-making in product development

# MLE part

# Project structure:
-Data/  # Raw data (generated)

-config.py  # Python file containing some global variables

-requirements.txt

-src/  # Folder containing all the main scripts

	--data_loader.py  # Script for downloading the datasets and saving them locally

	--data_prep.py  # Utility file containig all the functions for data preprocessing (including vectorization)

	--train/

		---train.py  # Training script. Preprocesses data using functions from data_prep.py, creates a model depending on user input, trains it and saves metrics, model and trained vectorizers

		---Dockerfile  # Dockerfile for building training image.

	--inference/

		---run_inference  # Running model script. Loads the data, model and vectorizers, preprocesses the data using the same functions from data_prep.py and trained vectorizers. Creates predictions using loaded model and saves metrics and predictions.

		---Dockerfile  # Dockerfile for building inference image.

# Training with Docker
All the commands must be ran in the project root directory (e.g. /epam_final_project)

Build image:

docker build -t sentiment_train -f src/train/Dockerfile .


Run training using Docker:

docker run -v "%cd%/Output:/app/Output" -v "%cd%/Data:/app/Data" sentiment_train

This will create Data folder with all the raw data, create and train the model, save the models, vectorizer and metrics to the Output folder.
-
Built docker image also supports this parameters:

--model - possible options: ["Baseline", "LReg", "NB", "SVM"]. Default: "SVM"

--normalization - possible options: ["lemm", "stem"]. Default: "lemm"

--vectorizer - possible options: ["BOW, TF-IDF"]. Default: "TF-IDF"


# Inference with Docker
All the commands must be ran in the project root directory (e.g. /epam_final_project)

Build image:

docker build -t sentiment_inference -f src/inference/Dockerfile .


Run training using Docker:

docker run -v "%cd%/Output:/app/Output" -v "%cd%/Data:/app/Data" sentiment_inference

This will load inference data from Data folder, load the model and vectorizer specified and save the metrics and predictions to the Output folder.
-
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




