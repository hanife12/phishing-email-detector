import re
import numpy as np

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9çğıöşü\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
    return text.split()

def build_vocab(texts, min_freq=2, max_features=5000):
    freq = {}
    for text in texts:
        tokens = tokenize(clean_text(text))
        for tok in tokens:
            freq[tok] = freq.get(tok, 0) + 1

    # frekans filtresi
    items = [(w, c) for w, c in freq.items() if c >= min_freq]
    items.sort(key=lambda x: x[1], reverse=True)

    if max_features is not None:
        items = items[:max_features]

    vocab = {w: i for i, (w, _) in enumerate(items)}
    return vocab

def texts_to_tfidf(texts, vocab, idf=None):
    N = len(texts)
    V = len(vocab)
    X_tf = np.zeros((N, V), dtype=float)

    for i, raw in enumerate(texts):
        tokens = tokenize(clean_text(raw))
        for tok in tokens:
            j = vocab.get(tok)
            if j is not None:
                X_tf[i, j] += 1

    if idf is None:
        df = np.sum(X_tf > 0, axis=0)
        idf = np.log((N) / (df + 1))

    doc_lens = X_tf.sum(axis=1, keepdims=True) + 1e-8
    tf_norm = X_tf / doc_lens

    return tf_norm * idf, idf

def train_test_split(X, y, test_ratio=0.2, seed=42):
    np.random.seed(seed)
    N = len(y)
    indices = np.arange(N)
    np.random.shuffle(indices)
    test_size = int(N * test_ratio)
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
