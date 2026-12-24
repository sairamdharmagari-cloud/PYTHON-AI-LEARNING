from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "I love machine learning",
    "Deep learning is amazing",
    "I love artificial intelligence",
    "Machine learning is powerful"
]
# Create BoW vectorizer
bag_of_words = CountVectorizer()

# Convert into numerical features
bow_matrix = bag_of_words.fit_transform(documents)

print("BoW Vocabulary:")
print(bag_of_words.get_feature_names_out())

print("BoW Matrix:")
print(bow_matrix.toarray())

# ---------------------------------------------------------------------------
# create tfidf vect
tf_idf = TfidfVectorizer()

# convert txt into TF_IDF values
tf_idf_matrix = tf_idf.fit_transform(documents)

print("TF_IDF Vocabulary:")
print(tf_idf.get_feature_names_out())

print("TF-IDF Matrix:")
print(tf_idf_matrix.toarray().round(3))