import joblib
import spacy

nlp = spacy.load("en_core_web_sm", disable=["parser","ner"])

def clean_text(text):
    doc = nlp(text)
    tokens = []
    for token in doc:
        if token.is_space or token.is_punct or token.is_stop:
            continue
        tokens.append(token.lemma_.lower())
    return " ".join(tokens)

model = joblib.load("artifacts/logreg.joblib")
vectorizer = joblib.load("artifacts/tfidf_vectorizer.joblib")

def predict(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]

while True:
    txt = input("Enter a sentence: ")
    if txt.lower() == "exit":
        break
    print("Prediction:", predict(txt))
