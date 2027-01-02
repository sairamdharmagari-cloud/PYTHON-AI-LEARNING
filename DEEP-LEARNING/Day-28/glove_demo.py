
import numpy as np

embeddings = {}

# Load pretrained GloVe vectors
with open("glove.6B.50d.txt", encoding="utf-8") as file:
    for line in file:
        values = line.split()

        word = values[0]
        vector = np.asarray(values[1:], dtype=float)

        embeddings[word] = vector

# Display one word vector
word = "king"

if word in embeddings:
    print("Word:", word)
    print("Embedding:", embeddings[word])
    print("Vector Shape:", embeddings[word].shape)
else:
    print("Word not found!")

# Compare two words using cosine similarity
def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

if "king" in embeddings and "queen" in embeddings:
    score = cosine_similarity(
        embeddings["king"],
        embeddings["queen"]
    )

    print("\nKing-Queen Similarity:", round(score, 3))