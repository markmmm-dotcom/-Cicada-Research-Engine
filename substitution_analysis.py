
import string
import random
import math
from collections import Counter

from quadgram_model import score_quadgrams


ALPHABET = string.ascii_uppercase

ENGLISH_FREQUENCIES = {
    "E": 0.1270, "T": 0.0906, "A": 0.0817,
    "O": 0.0751, "I": 0.0697, "N": 0.0675,
    "S": 0.0633, "H": 0.0609, "R": 0.0599,
    "D": 0.0425, "L": 0.0403, "C": 0.0278,
    "U": 0.0276, "M": 0.0241, "W": 0.0236,
    "F": 0.0223, "G": 0.0202, "Y": 0.0197,
    "P": 0.0193, "B": 0.0149, "V": 0.0098,
    "K": 0.0077, "J": 0.0015, "X": 0.0015,
    "Q": 0.0010, "Z": 0.0007
}


def analyze_letter_frequency(text):
    letters = [c for c in text.upper() if c in ALPHABET]
    total = len(letters)

    if total == 0:
        return {}

    counts = Counter(letters)

    return {
        char: {
            "count": counts[char],
            "percentage": round(counts[char] / total * 100, 2)
        }
        for char in ALPHABET if counts[char] > 0
    }


def rank_english_letters():
    return sorted(
        ENGLISH_FREQUENCIES,
        key=ENGLISH_FREQUENCIES.get,
        reverse=True
    )


def rank_cipher_letters(text):
    frequency = analyze_letter_frequency(text)

    return sorted(
        frequency,
        key=lambda char: frequency[char]["count"],
        reverse=True
    )


def build_frequency_hypothesis(text):
    cipher_order = rank_cipher_letters(text)
    english_order = rank_english_letters()

    return {
        cipher_char: english_char
        for cipher_char, english_char
        in zip(cipher_order, english_order)
    }


def apply_hypothesis(text, hypothesis):
    return "".join(
        hypothesis.get(char, char)
        for char in text.upper()
    )


def analyze_ngram_frequency(text, size):
    letters = "".join(
        char for char in text.upper()
        if char in ALPHABET
    )

    ngrams = [
        letters[i:i + size]
        for i in range(len(letters) - size + 1)
    ]

    counts = Counter(ngrams)
    total = len(ngrams)

    if total == 0:
        return {}

    return {
        item: {
            "count": count,
            "percentage": round(count / total * 100, 2)
        }
        for item, count in counts.most_common(20)
    }


def analyze_bigram_frequency(text):
    return analyze_ngram_frequency(text, 2)


def analyze_trigram_frequency(text):
    return analyze_ngram_frequency(text, 3)


def score_text(text):
    return score_quadgrams(text)


def random_key():
    letters = list(ALPHABET)
    random.shuffle(letters)
    return "".join(letters)


def decrypt_with_key(text, key):
    mapping = dict(zip(ALPHABET, key))

    return "".join(
        mapping.get(char, char)
        for char in text.upper()
    )


def swap_key_letters(key):
    letters = list(key)
    a, b = random.sample(range(26), 2)
    letters[a], letters[b] = letters[b], letters[a]
    return "".join(letters)



def crack_substitution(
    ciphertext,
    restarts=30,
    iterations=20000,
    start_temperature=20.0,
    cooling_rate=0.9995
):
    best_key = None
    best_text = ""
    best_score = float("-inf")

    letter_count = sum(
        char in ALPHABET
        for char in ciphertext.upper()
    )

    # Short texts need more independent attempts.
    if letter_count < 100:
        restarts = max(restarts, 100)
        iterations = max(iterations, 10000)
    elif letter_count < 300:
        restarts = max(restarts, 50)

    for restart in range(restarts):
        current_key = random_key()
        current_text = decrypt_with_key(ciphertext, current_key)
        current_score = score_text(current_text)

        temperature = start_temperature
        restart_best_score = current_score

        for iteration in range(iterations):
            candidate_key = swap_key_letters(current_key)
            candidate_text = decrypt_with_key(ciphertext, candidate_key)
            candidate_score = score_text(candidate_text)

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

            if current_score > restart_best_score:
                restart_best_score = current_score

            if current_score > best_score:
                best_key = current_key
                best_text = current_text
                best_score = current_score

            temperature *= cooling_rate

        print(
            f"Restart {restart + 1}/{restarts} "
            f"| Best score: {best_score:.2f}"
        )

    return {
        "key": best_key,
        "plaintext": best_text,
        "score": round(best_score, 4)
    }



if __name__ == "__main__":

    test_text = (
        "THE CICADA RESEARCH ENGINE IS DESIGNED TO STUDY "
        "UNKNOWN CIPHERS AND SEARCH FOR HIDDEN PATTERNS. "
        "CRYPTOGRAPHY REQUIRES CAREFUL ANALYSIS AND "
        "REPEATED EXPERIMENTS. EVERY HYPOTHESIS MUST BE "
        "TESTED BEFORE IT CAN BE ACCEPTED. "
    ) * 8

    from test_substitution import substitution_encrypt

    encrypted_text = substitution_encrypt(test_text)

    print("--- Letter frequency ---")
    print(analyze_letter_frequency(encrypted_text))

    print("\n--- Bigram frequency ---")
    print(analyze_bigram_frequency(encrypted_text))

    print("\n--- Trigram frequency ---")
    print(analyze_trigram_frequency(encrypted_text))

    hypothesis = build_frequency_hypothesis(encrypted_text)
    preliminary_text = apply_hypothesis(encrypted_text, hypothesis)

    print("\n--- Preliminary decryption ---")
    print(preliminary_text[:300])

    print("\n--- Automatic substitution search ---")

    result = crack_substitution(encrypted_text)

    print("\nKey:", result["key"])
    print("Score:", result["score"])

    print("Decrypted text:")
    print(result["plaintext"][:500])

    print("\n--- Score comparison ---")
    print("Original:", score_text(test_text))
    print("Ciphertext:", score_text(encrypted_text))
    print("Preliminary:", score_text(preliminary_text))
    print("Automatic:", result["score"])
