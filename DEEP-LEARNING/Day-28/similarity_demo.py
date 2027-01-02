from gensim.models import Word2Vec

sentences = [
    ["king", "queen", "royal", "palace"],
    ["king", "prince", "queen", "princess"],
    ["cat", "dog", "pet", "animal"],
    ["dog", "puppy", "pet", "animal"],
    ["car", "bus", "vehicle", "road"],
    ["car", "truck", "vehicle", "road"]
]

model = Word2Vec(
    sentences=sentences,
    vector_size=30,
    window=3,
    min_count=1,
    workers=1,
    epochs=200,
    seed=42
)

# Find similae words

word = "king"

similar_words = model.wv.most_similar(word,topn=3)

print("Similar words to:" ,word)

for similar_word ,score in similar_words:
    print(similar_word, ":", round(score, 3))

# calc similarity between 2 words

similarity = model.wv.similarity("cat" ,"dog")

print("\n Cat-Dog Similarity:", round(similarity, 3))