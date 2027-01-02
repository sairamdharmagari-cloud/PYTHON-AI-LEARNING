from gensim.models import Word2Vec

# Training sentences
sentences = [
    ["python", "is", "easy", "language"],
    ["python", "is", "used", "for", "ai"],
    ["machine", "learning", "is", "interesting"],
    ["deep", "learning", "uses", "neural", "networks"],
    ["ai", "uses", "machine", "learning"],
    ["python", "is", "useful", "for", "machine", "learning"]
]

#  Create and train Word2Vec model
model = Word2Vec(
    sentences=sentences,
    vector_size=40,
    window=3,
    min_count=1,
    sg=1,
    epochs=100
)

#  Print Python word embedding
print("Python word Embedding:")
print(model.wv["python"])

#  Print vector shape
print("\n Embedding Shape")
print(model.wv["python"].shape)


# Find three most similar words
print("\n Three Similar Words to Python:")

similar_words = model.wv.most_similar("python", topn=3)

for word, score in similar_words:
    print(word, ":", round(score,4))

# Calc Similarity

similarity = model.wv.similarity("machine", "learning")

print("\n Machine-Learning Similarity:")
print(round(similarity, 4))

