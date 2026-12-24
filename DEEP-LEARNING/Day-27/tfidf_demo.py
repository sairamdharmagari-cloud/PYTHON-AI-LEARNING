from sklearn.feature_extraction.text import TfidfVectorizer
# sentence
docx=[
    "Python is easy",
    "Python is powerful",
    "AI is interesting"
]

# create tfidf vect
vectorizer = TfidfVectorizer()

# convert txt into TF_IDF values
X = vectorizer.fit_transform(docx)

# display vocab
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# display TF_IDF matrix
print("\n TF-IDF Matrix:")
print(X.toarray().round(3))

