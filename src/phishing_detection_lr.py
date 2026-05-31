import pandas as pd
import numpy as np
import sys
import warnings

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from logistic_regression import LogisticRegressionCustom

warnings.filterwarnings("ignore")

if len(sys.argv) > 1:
    veri_dosyasi = sys.argv[1]
else:
    veri_dosyasi = "spam.csv"

print(f"\n[INFO] Veri seti: {veri_dosyasi}")

try:
    df = pd.read_csv(veri_dosyasi, encoding="latin-1")
except FileNotFoundError:
    print(f"\nHATA: '{veri_dosyasi}' dosyası bulunamadı!")
    sys.exit(1)

df.columns = [str(c).strip() for c in df.columns]


if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])


if 'v1' in df.columns and 'v2' in df.columns:
    df = df[['v1', 'v2']].copy()
    df.columns = ['label', 'text']

elif 'label' in df.columns and 'text' in df.columns:
    df = df[['label', 'text']].copy()

elif 'Email Text' in df.columns and 'Email Type' in df.columns:
    df = df[['Email Type', 'Email Text']].copy()
    df.columns = ['label', 'text']

    df['label'] = df['label'].astype(str).str.strip()
    label_map = {
        'Safe Email': 'ham',
        'Safe': 'ham',
        'Ham': 'ham',
        'Legitimate': 'ham',
        'Phishing Email': 'spam',
        'Phishing': 'spam',
        'Spam': 'spam',
        'Malicious': 'spam',
    }
    df['label'] = df['label'].map(label_map).fillna(df['label'])
else:
    print(f"[ERROR] Bilinmeyen veri formatı. Kolonlar: {df.columns.tolist()}")
    sys.exit(1)

df = df.dropna()

ham_sayisi = len(df[df["label"] == "ham"])
spam_sayisi = len(df[df["label"] == "spam"])
print(f"[INFO] Toplam: {len(df)} | Ham: {ham_sayisi} | Spam: {spam_sayisi}")

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna()

X_text = df["text"].astype(str)
y = df["label"].astype(int).to_numpy()

# Arkadaşınla aynı vektörleştirme yaklaşımı:
vectorizer = CountVectorizer(max_features=5000, stop_words="english")
X = vectorizer.fit_transform(X_text)

print("\n[INFO] 5-Fold Cross Validation uygulanıyor...")
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

scores = {"accuracy": [], "precision": [], "recall": [], "f1": []}
total_cm = np.zeros((2, 2), dtype=int)

threshold = 0.5  # istersen sonra 0.15/0.3 deneriz

for fold_no, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = LogisticRegressionCustom(lr=0.1, n_epochs=300)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)
    y_pred = (y_prob >= threshold).astype(int)

    scores["accuracy"].append(accuracy_score(y_test, y_pred))
    scores["precision"].append(precision_score(y_test, y_pred, zero_division=0))
    scores["recall"].append(recall_score(y_test, y_pred, zero_division=0))
    scores["f1"].append(f1_score(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    total_cm += cm

print("\n" + "="*50)
print("5-FOLD CROSS VALIDATION SONUÇLARI (Logistic Regression)")
print("="*50)
print(f"Accuracy:  {np.mean(scores['accuracy']):.4f} ± {np.std(scores['accuracy']):.4f}")
print(f"Precision: {np.mean(scores['precision']):.4f} ± {np.std(scores['precision']):.4f}")
print(f"Recall:    {np.mean(scores['recall']):.4f} ± {np.std(scores['recall']):.4f}")
print(f"F1 Score:  {np.mean(scores['f1']):.4f} ± {np.std(scores['f1']):.4f}")

print("\nConfusion Matrix (Tüm Fold'ların Toplamı):")
print(f"  TN={total_cm[0][0]} | FP={total_cm[0][1]} | FN={total_cm[1][0]} | TP={total_cm[1][1]}")
print("="*50)
