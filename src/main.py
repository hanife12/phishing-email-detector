import pandas as pd
import numpy as np

from preprocessing import build_vocab, texts_to_tfidf, train_test_split
from logistic_regression import LogisticRegressionCustom
from metrics import accuracy, precision_recall_f1, confusion_matrix

DATASET = "phishing"  # "spam" veya "phishing"

SPAM_PATH = "../data/spam.csv"
PHISH_PATH = "../data/Phishing_Email.csv"


def load_spam(path=SPAM_PATH):
    df = pd.read_csv(path, encoding="latin1")
    texts = df["v2"].astype(str).tolist()

    raw_labels = df["v1"].astype(str).str.lower().str.strip()
    mapping = {"ham": 0, "spam": 1}
    labels = raw_labels.map(mapping).values

    return texts, labels


def load_phishing(path=PHISH_PATH):
    df = pd.read_csv(path, encoding_errors="ignore")

    texts = df["Email Text"].astype(str).tolist()

    raw_labels = df["Email Type"].astype(str).str.lower().str.strip()
    mapping = {
        "safe email": 0,
        "phishing email": 1
    }

    labels = raw_labels.map(mapping)

    if labels.isna().any():
        unknowns = raw_labels[labels.isna()].unique()
        raise ValueError(f"Bilinmeyen Email Type değerleri bulundu: {unknowns}")

    return texts, labels.values.astype(int)


if __name__ == "__main__":
    if DATASET == "spam":
        texts, labels = load_spam()
    else:
        texts, labels = load_phishing()

    print("0 sayısı:", np.sum(labels == 0))
    print("1 sayısı:", np.sum(labels == 1))
    print("Toplam:", len(labels))

    vocab = build_vocab(texts, min_freq=2, max_features=2000)
    X_all, idf = texts_to_tfidf(texts, vocab)

    X_train, X_test, y_train, y_test = train_test_split(X_all, labels, test_ratio=0.2)

    model = LogisticRegressionCustom(lr=0.1, n_epochs=300)
    model.fit(X_train, y_train)

    best_threshold = 0.5  
    y_pred = model.predict(X_test, threshold=best_threshold)

    acc = accuracy(y_test, y_pred)
    prec, rec, f1 = precision_recall_f1(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n=== Final Model (dataset={DATASET}, threshold={best_threshold}) ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print("Confusion matrix:\n", cm)
