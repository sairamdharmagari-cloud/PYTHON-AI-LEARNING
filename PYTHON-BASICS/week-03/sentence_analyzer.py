
# Task 3: Sentence Analyzer using Functions and Dictionaries

import string

# Function 1: Clean and split the sentence into words
def get_words(sentence):
    # Convert text to lowercase
    sentence = sentence.lower()

    # Remove punctuation
    sentence = sentence.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Split sentence into individual words
    words = sentence.split()

    return words


# Function 2: Count total words
def count_words(words):
    return len(words)


# Function 3: Find the longest word
def find_longest_word(words):
    if not words:
        return "No words found"

    return max(words, key=len)


# Function 4: Count frequency of each word
def count_frequency(words):
    frequency = {}

    for word in words:
        if word in frequency:
            frequency[word] += 1
        else:
            frequency[word] = 1

    return frequency


# Main program
sentence = input("Enter a sentence: ")

words = get_words(sentence)

if not words:
    print("Please enter a sentence containing words.")
else:
    total = count_words(words)
    longest = find_longest_word(words)
    frequency = count_frequency(words)

    print("\n========== SENTENCE ANALYSIS ==========")

    print("Original Sentence:", sentence)
    print("Total Words:", total)
    print("Longest Word:", longest)

    print("\nWord Frequency:")

    for word, count in frequency.items():
        print(word, ":", count)
