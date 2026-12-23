
import re

# Original text
text = "Hello!!! I am learning NLP in 2026. NLP is AMAZING!"

print("Original Text:", text)

# Convert text to lowercase
cleaned_text = text.lower()
print("\nLowercase:", cleaned_text)

# Remove punctuation and special characters
cleaned_text = re.sub(r"[^a-z0-9\s]", "", cleaned_text)
print("Without Punctuation:", cleaned_text)

# Remove extra spaces
cleaned_text = " ".join(cleaned_text.split())
print("Final Cleaned Text:", cleaned_text)
