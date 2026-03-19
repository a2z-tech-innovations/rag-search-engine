import json
import os
import string

from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

DEFAULT_SEARCH_LIMIT = 5

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")


def load_movies() -> list[dict]:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    return data["movies"]


def load_stopwords() -> list[str]:
    with open(STOPWORDS_PATH, "r") as f:
        return f.read().splitlines()


def tokenize_string(input_string: str) -> list[str]:
    stopwords = load_stopwords()
    translator = str.maketrans("", "", string.punctuation)
    tokens = [t for t in input_string.translate(translator).lower().split() if t]
    return [stemmer.stem(t) for t in tokens if t not in stopwords]
