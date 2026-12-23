import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

# Sample sentence
text = "I am leraning the basics of Natural Language Processing"

# Convert sentence into individual words
words = word_tokenize(text)

# Get English stop words
stop_words = set(stopwords.words("english"))

# Remove stop words

filtered_words = [
    word for word in words
    if word.lower() not in stop_words
]

print("Original Text:" , text)

print("\n Tokenized Words:", words)

print("\n Stop words:")
print([word for word in words if word.lower() in stop_words])

print("\n After Removing Stop Words:", filtered_words)

print("\n Final Sentence:")
print( " ".join(filtered_words))