from sklearn.feature_extraction.text import CountVectorizer

# Sample sentence
documents =[
    "I love Python",
    "I love Artificial Intelligence",
    "Python is Amazing"
]

# Create BoW vectorizer
vectorizer = CountVectorizer()

# Convert into numerical features
X = vectorizer.fit_transform(documents)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display numerical representation
print("\n Bog of Words Matrix:")
print(X.toarray())





