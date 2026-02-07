import re
import contractions
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
stop_words.remove("no") # this word may carry meaning in case of sentiment analysis

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()



# ----------------------------------------Steps of preprocessing-------------------------------------------
def clean_url(text): # I don't think there are any links in the dataset, but just in case I'm removing them
    return re.sub(r"http\S+", '', text)


def expand_contractions(text):  # expanding contractions (e.g. I'm -> I am)
    return contractions.fix(text)


def clean_special(text):    # removing special symbols (#!?.,*/ ...)
    text = text.lower()
    return re.sub(r'[^a-z\s]', '', text)


def tokenize(text):     # turning text into tokens
    return word_tokenize(text)


def clean_stopwords(text):  # removing stopwords from the text
    return [token for token in text if token not in stop_words]


def lemmatize(text):    # lemmatizing text (convert words into simpler forms) for decreasing vector space size
    return [lemmatizer.lemmatize(word=token, pos='v') for token in text]

# Either lemmatizer() or stem() function are applied, depending on user input

def stem(text):     # more primitive function for convertion into simpler forms
    return [stemmer.stem(token) for token in text]


def clean_length(text):     # removing tokens with length <= 2 (noise left after previous steps). "no" token is explicitally excluded from the function
    return [token for token in text if (len(token) > 2 or token == "no")]

def return_string(text):
    return " ".join(text)


def prepare_data(df, normalization: str = "lemm"): # main function for applying preprocessing steps in order
    review_col = "review"
    target_col = "sentiment"

    print("Cleaning URls, 1/8")
    df[review_col] = df[review_col].apply(clean_url)
    print("Expanding contractions, 2/8")
    df[review_col] = df[review_col].apply(expand_contractions)
    print("Cleaning special symbols, 3/8")
    df[review_col] = df[review_col].apply(clean_special)
    print("Tokenizing, 4/8")
    df[review_col] = df[review_col].apply(tokenize)
    print("Cleaning stopwords, 5/8")
    df[review_col] = df[review_col].apply(clean_stopwords)

    if normalization == "lemm":
        print("Applying lemmatization, 6/8")
        df[review_col] = df[review_col].apply(lemmatize)
    elif normalization == "stem":
        print("Applying stemming, 6/8")
        df[review_col] = df[review_col].apply(stem)

    print("Removing noise, 7/8")
    df[review_col] = df[review_col].apply(clean_length)
    print("encoding target variable to binary 8/8")
    df[target_col] = df[target_col].map({"positive": 1,
                                         "negative": 0})
    
    df[review_col] = df[review_col].apply(return_string)
    print("data preparation complete")

    return df
# ---------------------------------------------------------------------------------------------------------


# ------------------------------------------Vectorizers----------------------------------------------------
def TFIDF(train, test): # vectorize using TF-IDF
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000)
    train = vectorizer.fit_transform(train)
    test = vectorizer.transform(test)
    return train, test, vectorizer


def BagOfWords(train, test): # vectorize using bagofwords method
    vectorizer = CountVectorizer()
    train = vectorizer.fit_transform(train)
    test = vectorizer.transform(test)
    return train, test, vectorizer
# ---------------------------------------------------------------------------------------------------------

# ----------------------------------------Utility functions------------------------------------------------
def XY_split(df, target=""): # split X and Y based on the target variable
    X = df.drop([target], axis=1)
    Y = df[target]
    return X, Y