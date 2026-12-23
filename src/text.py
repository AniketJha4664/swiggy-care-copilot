"""Ticket text cleaning, preprocessing, and manual TF-IDF."""
 
import math
import re
from pathlib import Path
 
import pandas as pd
import nltk
 
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
 
 
DATA_PATH = Path("data/raw/tickets.csv")
 
# Download required NLTK resources if missing.
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)
 
STOP_WORDS = set(stopwords.words("english"))
 
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()
 
 
def clean_text(s: str) -> str:
    """Clean ticket text in the exact assignment-required order."""
 
    text = str(s).lower()
 
    # Remove URLs.
    text = re.sub(r"https?://\S+", " ", text)
 
    # Remove mentions.
    text = re.sub(r"@\w+", " ", text)
 
    # Remove hashtags.
    text = re.sub(r"#\w+", " ", text)
 
    # Remove order references.
    text = re.sub(r"order\s*#?ord\d+", " ", text)
 
    # Remove punctuation and digits.
    text = re.sub(r"[^a-z\s]", " ", text)
 
    # Tokenize using whitespace.
    tokens = text.split()
 
    return " ".join(tokens)
 
 
def preprocess(s: str) -> str:
    """Remove stopwords and apply WordNet lemmatization."""
 
    cleaned = clean_text(s)
 
    tokens = cleaned.split()
 
    processed = [
        LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in STOP_WORDS
    ]
 
    return " ".join(processed)
 
 
def tfidf_manual(corpus, doc_index, term):
    """Calculate manual TF-IDF using assignment formulas."""
 
    documents = [
        doc.split() if isinstance(doc, str) else doc
        for doc in corpus
    ]
 
    term = term.lower()
 
    document = documents[doc_index]
 
    if len(document) == 0:
        return 0.0
 
    tf = document.count(term) / len(document)
 
    df = sum(
        1 for doc in documents
        if term in doc
    )
 
    if df == 0:
        return 0.0
 
    idf = math.log(len(documents) / df)
 
    return tf * idf
 
 
def validate_cleaning(texts):
    """Verify that forbidden patterns are absent after cleaning."""
 
    forbidden_patterns = [
        r"https?://\S+",
        r"@\w+",
        r"#\w+",
        r"order\s*#?ord\d+",
        r"[^a-z\s]",
    ]
 
    for text in texts:
        cleaned = clean_text(text)
 
        for pattern in forbidden_patterns:
            assert not re.search(
                pattern, cleaned
            ), f"Cleaning failed: {cleaned}"
 
    return True
 
 
def main():
 
    tickets = pd.read_csv(DATA_PATH)
 
    print("Total tickets:", len(tickets))
 
    assert len(tickets) == 900
 
    assert tickets["ticket_text"].notna().all()
 
    texts = tickets["ticket_text"].astype(str)
 
    validate_cleaning(texts)
 
    print("Cleaning validation: PASS")
 
    print("\n=== FIVE BEFORE/AFTER EXAMPLES ===")
 
    for original in texts.head(5):
        print("\nOriginal:", original)
        print("Cleaned :", clean_text(original))
        print("Processed:", preprocess(original))
 
    print("\n=== STEMMING VS LEMMATIZATION ===")
 
    examples = [
        "running",
        "studies",
        "deliveries",
    ]
 
    for word in examples:
        print(
            word,
            "Stem:",
            STEMMER.stem(word),
            "Lemma:",
            LEMMATIZER.lemmatize(word),
        )
 
    print("\n=== MANUAL TF-IDF EXAMPLE ===")
 
    corpus = [
        preprocess(text).split()
        for text in texts.head(10)
    ]
 
    term = corpus[0][0]
 
    score = tfidf_manual(
        corpus,
        doc_index=0,
        term=term,
    )
 
    print("Term:", term)
    print("TF-IDF:", round(score, 4))
 
 
if __name__ == "__main__":
    main()

# CLASSIFIER 1 - TF-IDF + LOGISTIC REGRESSION

 
import joblib
 
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
 
 
TFIDF_MODEL_PATH = Path("models/ticket_tfidf_v1.pkl")
 
 
def train_tfidf_classifier():
 
    tickets = pd.read_csv(DATA_PATH)
 
    X = tickets["ticket_text"].astype(str).apply(preprocess)
 
    y = tickets["category"]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
 
    print("\n=== CLASSIFIER 1: TF-IDF + LOGISTIC REGRESSION ===")
 
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
 
    print("\nTest class distribution:")
    print(y_test.value_counts())
 
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(
            max_iter=1000,
            random_state=42,
        )),
    ])
 
    pipeline.fit(X_train, y_train)
 
    predictions = pipeline.predict(X_test)
 
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
    )
 
    accuracy = accuracy_score(y_test, predictions)
 
    print("\nAccuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
 
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
 
    labels = sorted(y.unique())
 
    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    ))
 
    TFIDF_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
 
    joblib.dump(
        pipeline,
        TFIDF_MODEL_PATH,
    )
 
    print("\nSaved model:", TFIDF_MODEL_PATH)
 
    if macro_f1 < 0.85:
        print(
            "WARNING: Macro-F1 below required 0.85."
        )
 
    return pipeline, macro_f1
 
 
if __name__ == "__main__":
    train_tfidf_classifier()

# CLASSIFIER 2 - MINILM EMBEDDINGS + PYTORCH MLP


import numpy as np
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder


MLP_MODEL_PATH = Path("models/ticket_mlp_v1.pt")

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

RANDOM_STATE = 42


class TicketMLP(nn.Module):
    """MLP classifier for 384-dimensional sentence embeddings."""

    def __init__(self, num_classes=6):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def train_mlp_classifier():

    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    tickets = pd.read_csv(DATA_PATH)

    # Light cleaning only; do not stem or lemmatize.
    texts = tickets["ticket_text"].astype(str).apply(clean_text)

    labels = tickets["category"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    # Use the same stratified 80/20 split.
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\n=== CLASSIFIER 2: MINILM + PYTORCH MLP ===")

    print("Training samples:", len(X_train_text))
    print("Testing samples:", len(X_test_text))

    print("\nLoading SentenceTransformer...")

    embedder = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
    )

    X_train_embeddings = embedder.encode(
        X_train_text.tolist(),
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    X_test_embeddings = embedder.encode(
        X_test_text.tolist(),
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    assert X_train_embeddings.shape[1] == 384
    assert X_test_embeddings.shape[1] == 384

    X_train_tensor = torch.tensor(
        X_train_embeddings,
        dtype=torch.float32,
    )

    X_test_tensor = torch.tensor(
        X_test_embeddings,
        dtype=torch.float32,
    )

    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.long,
    )

    model = TicketMLP(
        num_classes=len(encoder.classes_)
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    EPOCHS = 120

    print("\nTraining MLP...")

    for epoch in range(EPOCHS):

        model.train()

        # Required five-step training loop
        optimizer.zero_grad()

        outputs = model(X_train_tensor)

        loss = criterion(
            outputs,
            y_train_tensor,
        )

        loss.backward()

        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS}, "
                f"Loss: {loss.item():.6f}"
            )

    # Evaluation
    model.eval()

    with torch.no_grad():

        test_logits = model(X_test_tensor)

        predictions = torch.argmax(
            test_logits,
            dim=1,
        ).numpy()

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
    )

    print("\nMLP Accuracy:", round(accuracy, 4))
    print("MLP Macro-F1:", round(macro_f1, 4))

    print("\nMLP Classification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=encoder.classes_,
        )
    )

    print("\nMLP Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
        )
    )

    MLP_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": encoder.classes_.tolist(),
            "embedding_model": EMBEDDING_MODEL_NAME,
            "macro_f1": float(macro_f1),
        },
        MLP_MODEL_PATH,
    )

    print("\nSaved model:", MLP_MODEL_PATH)

    return model, macro_f1


if __name__ == "__main__":
    train_mlp_classifier()


# TICKET ROUTING


from functools import lru_cache


@lru_cache(maxsize=1)
def load_tfidf_model():
    return joblib.load(TFIDF_MODEL_PATH)


@lru_cache(maxsize=1)
def load_mlp_artifacts():

    checkpoint = torch.load(
        MLP_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = TicketMLP(
        num_classes=len(checkpoint["classes"])
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    embedder = SentenceTransformer(
        checkpoint["embedding_model"],
        device="cpu",
    )

    return model, embedder, checkpoint["classes"]


def classify_ticket(text: str) -> tuple[str, float]:
    """Return predicted ticket category and confidence."""

    # Set this based on your actual Macro-F1 comparison.
    WINNING_MODEL = "tfidf"

    if WINNING_MODEL == "tfidf":

        pipeline = load_tfidf_model()

        processed = preprocess(text)

        probabilities = pipeline.predict_proba(
            [processed]
        )[0]

        index = int(np.argmax(probabilities))

        label = pipeline.classes_[index]

        confidence = float(probabilities[index])

        return label, confidence

    elif WINNING_MODEL == "mlp":

        model, embedder, classes = load_mlp_artifacts()

        cleaned = clean_text(text)

        embedding = embedder.encode(
            [cleaned],
            convert_to_numpy=True,
        )

        tensor = torch.tensor(
            embedding,
            dtype=torch.float32,
        )

        model.eval()

        with torch.no_grad():

            logits = model(tensor)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0].numpy()

        index = int(np.argmax(probabilities))

        label = classes[index]

        confidence = float(probabilities[index])

        return label, confidence

    else:
        raise ValueError(
            "WINNING_MODEL must be 'tfidf' or 'mlp'."
        )