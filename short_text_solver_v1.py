import string
import random
import math
import re
from collections import Counter

from quadgram_model_v1 import score_quadgrams


ALPHABET = string.ascii_uppercase


# English letter frequencies
ENGLISH_FREQUENCIES = {
    "E": 12.70, "T": 9.06, "A": 8.17,
    "O": 7.51, "I": 6.97, "N": 6.75,
    "S": 6.33, "H": 6.09, "R": 5.99,
    "D": 4.25, "L": 4.03, "C": 2.78,
    "U": 2.76, "M": 2.41, "W": 2.36,
    "F": 2.23, "G": 2.02, "Y": 1.97,
    "P": 1.93, "B": 1.49, "V": 0.98,
    "K": 0.77, "J": 0.15, "X": 0.15,
    "Q": 0.10, "Z": 0.07
}


COMMON_BIGRAMS = [
    "TH", "HE", "IN", "ER", "AN", "RE",
    "ON", "AT", "EN", "ND", "TI", "ES",
    "OR", "TE", "OF", "ED", "IS", "IT"
]


COMMON_TRIGRAMS = [
    "THE", "AND", "ING", "HER", "ERE",
    "ENT", "THA", "NTH", "WAS", "ETH",
    "FOR", "HIS", "ATI", "ALL", "TER"
]


def normalize_text(text):
    return "".join(
        char for char in text.upper()
        if char in ALPHABET
    )


def word_pattern(word):
    mapping = {}
    result = []

    for char in word.upper():
        if char not in mapping:
            mapping[char] = len(mapping)

        result.append(mapping[char])

    return tuple(result)


def analyze_word_patterns(text):
    words = re.findall(r"[A-Z]+", text.upper())
    results = Counter(word_pattern(word) for word in words)

    return results


def analyze_letter_frequency(text):
    letters = normalize_text(text)

    if not letters:
        return {}

    counts = Counter(letters)
    total = len(letters)

    return {
        letter: {
            "count": counts[letter],
            "percentage": round(
                counts[letter] / total * 100, 2
            )
        }
        for letter in ALPHABET
    }


def analyze_ngrams(text, size):
    letters = normalize_text(text)

    ngrams = [
        letters[i:i + size]
        for i in range(len(letters) - size + 1)
    ]

    counts = Counter(ngrams)

    return counts.most_common(20)


def frequency_hypothesis(ciphertext):
    cipher_counts = Counter(normalize_text(ciphertext))

    cipher_order = sorted(
        cipher_counts,
        key=cipher_counts.get,
        reverse=True
    )

    english_order = sorted(
        ENGLISH_FREQUENCIES,
        key=ENGLISH_FREQUENCIES.get,
        reverse=True
    )

    return dict(zip(cipher_order, english_order))


def decrypt_with_key(text, key):
    mapping = dict(zip(ALPHABET, key))

    return "".join(
        mapping.get(char, char)
        for char in text.upper()
    )


def random_key():
    letters = list(ALPHABET)
    random.shuffle(letters)
    return "".join(letters)


def swap_key(key):
    letters = list(key)

    a, b = random.sample(range(26), 2)

    letters[a], letters[b] = letters[b], letters[a]

    return "".join(letters)


def score_candidate(text):
    return score_quadgrams(text)


def search_candidate(
    ciphertext,
    initial_key,
    iterations=10000,
    temperature=15.0,
    cooling_rate=0.9995
):
    current_key = initial_key
    current_text = decrypt_with_key(ciphertext, current_key)
    current_score = score_candidate(current_text)

    best_key = current_key
    best_text = current_text
    best_score = current_score

    for _ in range(iterations):
        candidate_key = swap_key(current_key)
        candidate_text = decrypt_with_key(ciphertext, candidate_key)
        candidate_score = score_candidate(candidate_text)

        difference = candidate_score - current_score

        if difference > 0 or (
            temperature > 0
            and random.random() < math.exp(
                max(-700, difference / temperature)
            )
        ):
            current_key = candidate_key
            current_text = candidate_text
            current_score = candidate_score

        if current_score > best_score:
            best_key = current_key
            best_text = current_text
            best_score = current_score

        temperature *= cooling_rate

    return {
        "key": best_key,
        "plaintext": best_text,
        "score": best_score
    }


def solve_short_text(
    ciphertext,
    restarts=100,
    iterations=10000
):
    letters = normalize_text(ciphertext)

    if len(letters) < 4:
        raise ValueError(
            "Text must contain at least 4 English letters."
        )

    candidates = []

    # Candidate 1: frequency-based key
    hypothesis = frequency_hypothesis(ciphertext)

    frequency_key = "".join(
        hypothesis.get(char, char)
        for char in ALPHABET
    )

    candidates.append(frequency_key)

    # Candidate 2: random keys
    for _ in range(restarts):
        candidates.append(random_key())

    best_result = None

    for index, initial_key in enumerate(candidates, start=1):

        result = search_candidate(
            ciphertext,
            initial_key,
            iterations=iterations
        )

        if (
            best_result is None
            or result["score"] > best_result["score"]
        ):
            best_result = result

        if index % 10 == 0:
            print(
                f"Candidates: {index}/{len(candidates)} "
                f"| Best score: {best_result['score']:.2f}"
            )

    return best_result


if __name__ == "__main__":

    test_text = (
        "THE CICADA RESEARCH ENGINE "
        "STUDIES UNKNOWN CIPHERS."
    )

    from test_substitution import substitution_encrypt

    key = random_key()

    mapping = dict(zip(ALPHABET, key))

    ciphertext = "".join(
        mapping.get(char, char)
        for char in test_text
    )

    print("--- SHORT TEXT ANALYSIS ---")

    print("Ciphertext:", ciphertext)

    print("\nLetter frequency:")
    print(analyze_letter_frequency(ciphertext))

    print("\nBigram frequency:")
    print(analyze_ngrams(ciphertext, 2))

    print("\nTrigram frequency:")
    print(analyze_ngrams(ciphertext, 3))

    print("\nWord patterns:")
    print(analyze_word_patterns(ciphertext))

    print("\n--- SOLVING ---")

    result = solve_short_text(ciphertext)

    print("\nRecovered key:", result["key"])
    print("Score:", result["score"])
    print("Decrypted text:")
    print(result["plaintext"])