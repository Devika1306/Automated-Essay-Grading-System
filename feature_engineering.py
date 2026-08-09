import re

def extract_features(text):

    # Word count
    words = text.split()
    word_count = len(words)

    # Sentence count
    sentences = re.split(r'[.!?]+', text)
    sentence_count = len(sentences)

    # Average word length
    avg_word_length = sum(len(word) for word in words) / (word_count + 1)

    # Unique words
    unique_words = len(set(words))

    features = {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_word_length, 2),
        "unique_words": unique_words
    }

    return features