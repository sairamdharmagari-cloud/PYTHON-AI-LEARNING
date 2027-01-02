from gensim.models import Word2Vec

sentences = [
    ["i", "love", "python", "programming"],
    ["python", "is", "a", "programming", "language"],
    ["i", "love", "machine", "learning"],
    ["machine", "learning", "is", "interesting"],
    ["deep", "learning", "uses", "neural", "networks"],
    ["python", "is", "useful", "for", "ai"],
    ["artificial", "intelligence", "is", "interesting"]
]

# Create and train Word2vec model

model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=1,
    epochs=100,
    seed=42
)

# Display vector for a word

word = "python"

print("Word:",word)
print("\n Word Embedding:")
print(model.wv[word])

print("\n Embedding Shape:")
print(model.wv[word].shape)