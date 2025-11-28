import os, sys, random, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report, ConfusionMatrixDisplay

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DATA_PATH = "C:\\Users\\Admin\\Desktop\\NEW\\communication_quality_dataset_5000.csv" 
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Place the CSV there (columns: text,label).")
df = pd.read_csv(DATA_PATH)
print("Loaded dataset shape:", df.shape)
print("Label distribution:\n", df['label'].value_counts())

def ensure_spacy():
    try:
        import spacy
    except Exception:
        print("Installing spaCy...")
        os.system(f"{sys.executable} -m pip install -q spacy")
        import spacy
    try:
        spacy.load("en_core_web_sm")
    except Exception:
        print("Downloading en_core_web_sm...")
        os.system(f"{sys.executable} -m spacy download en_core_web_sm")
ensure_spacy()

import spacy
nlp = spacy.load("en_core_web_sm", disable=["parser","ner"])

def preprocess_texts(texts):
    processed = []
    for doc in nlp.pipe(texts, batch_size=128):
        tokens = []
        for token in doc:
            if token.is_space or token.is_punct or token.is_stop:
                continue
            lemma = token.lemma_.strip()
            if lemma == "":
                continue
            tokens.append(lemma.lower())
        processed.append(" ".join(tokens))
    return processed

print("Preprocessing texts...")
df['text_clean'] = preprocess_texts(df['text'].astype(str).tolist())

X = df['text_clean'].tolist()
y = df['label'].tolist()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
print("Train/test sizes:", len(X_train), len(X_test))

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("TF-IDF vocab size:", len(vectorizer.get_feature_names_out()))

print("Training Logistic Regression...")
logreg = LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)
logreg.fit(X_train_vec, y_train)

print("Training LinearSVC...")
svm = LinearSVC(max_iter=20000, random_state=RANDOM_SEED)
svm.fit(X_train_vec, y_train)

def evaluate_model(model):
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(df['label'].unique()))
    return {"acc": acc, "report": report, "cm": cm, "y_pred": y_pred}

labels_order = sorted(df['label'].unique())
eval_log = evaluate_model(logreg)
eval_svm = evaluate_model(svm)

print("\nLogistic Regression Accuracy:", eval_log['acc'])
print(eval_log['report'])
print("Confusion Matrix (LogReg):\n", eval_log['cm'])

print("\nLinearSVC Accuracy:", eval_svm['acc'])
print(eval_svm['report'])
print("Confusion Matrix (SVM):\n", eval_svm['cm'])

best_model = logreg if eval_log['acc'] >= eval_svm['acc'] else svm
best_name = "logreg" if eval_log['acc'] >= eval_svm['acc'] else "svm"
model_path = os.path.join(ARTIFACT_DIR, f"{best_name}.joblib")
vec_path = os.path.join(ARTIFACT_DIR, "tfidf_vectorizer.joblib")
joblib.dump(best_model, model_path)
joblib.dump(vectorizer, vec_path)

report_path = os.path.join(ARTIFACT_DIR, f"{best_name}_classification_report.txt")
with open(report_path, "w") as f:
    f.write(f"Accuracy: {eval_log['acc'] if best_name=='logreg' else eval_svm['acc']}\n\n")
    f.write(eval_log['report'] if best_name=='logreg' else eval_svm['report'])

label_dist_path = os.path.join(ARTIFACT_DIR, "label_distribution.csv")
df['label'].value_counts().to_csv(label_dist_path, header=True)

cm = eval_log['cm'] if best_name == "logreg" else eval_svm['cm']
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_order)
fig, ax = plt.subplots(figsize=(5,5))
disp.plot(ax=ax)
plt.title(f"Confusion Matrix ({best_name})")
plt.tight_layout()
fig_path = os.path.join(ARTIFACT_DIR, f"confusion_matrix_{best_name}.png")
fig.savefig(fig_path)
plt.close(fig)

print("\nSaved artifacts to:", ARTIFACT_DIR)
for fname in sorted(os.listdir(ARTIFACT_DIR)):
    print("-", fname)

def predict_sentence(sent, model_path=model_path, vec_path=vec_path):
    model = joblib.load(model_path)
    vec = joblib.load(vec_path)
    # simple preproc (spaCy) - reusing nlp from above
    clean = " ".join([t.lemma_.lower() for t in nlp(sent) if not (t.is_stop or t.is_punct or t.is_space)])
    X = vec.transform([clean])
    return model.predict(X)[0]
