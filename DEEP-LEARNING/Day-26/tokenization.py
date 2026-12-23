import re 

text = "I Love Python !"

# convert text to lowercase
text= text.lower()

# Remove punctuations and split into words
tokens = re.findall(r"\b\w+\b", text)

print("original text:" ,text)
print("Tokens:", tokens)
print("Num of tokens:", len(tokens))


# Simple sentence splitting
sentences = re.split(r"(?<=[.!?])\s+", text)

print("\nSentence Tokens:")
print(sentences)