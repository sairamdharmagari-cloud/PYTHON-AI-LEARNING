import re 

text = "I am learning Python and Artificial Intelligence!"

# Convert to lowercase
text = text.lower()
# Remove punctuation
cleaned_text = re.sub(r"[^a-z0-9\s]", "", text)
print(text)

# Tokenization
words =  re.findall(r"\b\w+\b",text)

# Define stop words
stop_words = {
    "i", "am", "the", "of", "is", "are", "and"
}

#  Remove stop word

filtered_words= [
    word for word in words
    if word not in stop_words
]

# Display Results
print("\n Original Text:")
print(text)


print("\nWords Before Stop-word Removal:")
print(words)

print("\nWords After Stop-word Removal:")
print(filtered_words)

# Step 7: Count words
print("\nTotal Words Before:", len(words))
print("Total Words After:", len(filtered_words))