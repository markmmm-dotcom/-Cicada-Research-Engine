import string
import random
import math
import re
import json
import hashlib

from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from datetime import datetime, timezone

from quadgram_model import (
    score_quadgrams,
    score_bigrams,
    score_trigrams,
    score_language_model
)


WORDLIST_PATH = (
    Path(__file__).parent
    / "data"
    / "english_words_clean.txt"
)

RESULTS_PATH = Path(__file__).parent / "best_results.json"


def load_dictionary():
    with open(WORDLIST_PATH, "r", encoding="utf-8") as file:
        words = {
            line.strip().upper()
            for line in file
            if line.strip()
        }

    grouped = {}

    for word in words:
        grouped.setdefault(len(word), set()).add(word)

    return words, grouped


ENGLISH_WORDS, WORDS_BY_LENGTH = load_dictionary()

ALPHABET = string.ascii_uppercase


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


def dictionary_score(text):
    words = re.findall(r"[A-Z]+", text.upper())

    if not words:
        return 0.0

    known_words = sum(
        word in ENGLISH_WORDS
        for word in words
    )

    return known_words / len(words)


def approximate_dictionary_score(text):
    words = re.findall(r"[A-Z]+", text.upper())

    if not words:
        return 0.0

    total_score = 0.0

    for word in words:
        if word in ENGLISH_WORDS:
            total_score += 1.0
            continue

        possible_matches = [
            candidate
            for candidate in ENGLISH_WORDS
            if abs(len(candidate) - len(word)) <= 1
        ]

        if not possible_matches:
            continue

        best_match = max(
            SequenceMatcher(None, word, candidate).ratio()
            for candidate in possible_matches
        )

        total_score += best_match

    return total_score / len(words)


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


def find_pattern_matches(word):
    pattern = word_pattern(word)

    return {
        candidate
        for candidate in WORDS_BY_LENGTH.get(len(word), set())
        if word_pattern(candidate) == pattern
    }


def is_pattern_compatible(cipher_word, candidate_word):
    if len(cipher_word) != len(candidate_word):
        return False

    return (
        word_pattern(cipher_word)
        == word_pattern(candidate_word)
    )


def find_compatible_words(cipher_word):
    pattern = word_pattern(cipher_word)

    possible_words = WORDS_BY_LENGTH.get(
        len(cipher_word), set()
    )

    return sorted(
        word
        for word in possible_words
        if word_pattern(word) == pattern
    )


def check_word_constraints(text):
    words = re.findall(r"[A-Z]+", text.upper())

    results = []

    for word in words:
        matches = find_compatible_words(word)

        results.append({
            "cipher_word": word,
            "pattern": word_pattern(word),
            "possible_words": matches,
            "candidate_count": len(matches)
        })

    return results


def analyze_pattern_matches(text):
    words = re.findall(r"[A-Z]+", text.upper())

    results = []

    for word in words:
        matches = find_pattern_matches(word)

        results.append({
            "word": word,
            "pattern": word_pattern(word),
            "matches": sorted(matches)
        })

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

    # Буквы шифротекста по частоте появления
    cipher_order = sorted(
        cipher_counts,
        key=cipher_counts.get,
        reverse=True
    )

    # Добавляем отсутствующие буквы
    cipher_order += [
        char for char in ALPHABET
        if char not in cipher_counts
    ]

    # Частотный порядок английского алфавита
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
    language = score_language_model(text)
    dictionary = dictionary_score(text)

    return {
        "bigram_score": language["bigram_score"],
        "trigram_score": language["trigram_score"],
        "quadgram_score": language["quadgram_score"],
        "language_score": language["combined_score"],
        "dictionary_score": dictionary,
        "combined_score": (
            language["combined_score"]
            + dictionary * 2
        )
    }


def search_candidate(
    ciphertext,
    initial_key,
    iterations=10000,
    temperature=15.0,
    cooling_rate=0.9995
):
    current_key = initial_key
    current_text = decrypt_with_key(ciphertext, current_key)
    current_scores = score_candidate(current_text)
    current_score = current_scores["combined_score"]

    best_key = current_key
    best_text = current_text
    best_score = current_score

    for _ in range(iterations):
        candidate_key = swap_key(current_key)
        candidate_text = decrypt_with_key(ciphertext, candidate_key)
        candidate_scores = score_candidate(candidate_text)
        candidate_score = candidate_scores["combined_score"]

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

    final_scores = score_candidate(best_text)

    return {
    "key": best_key,
    "plaintext": best_text,
    "score": best_score,
    "bigram_score": final_scores["bigram_score"],
    "trigram_score": final_scores["trigram_score"],
    "quadgram_score": final_scores["quadgram_score"],
    "language_score": final_scores["language_score"],
    "dictionary_score": final_scores["dictionary_score"]
}


def load_saved_results(ciphertext):
    fingerprint = hashlib.sha256(
    (
            normalize_text(ciphertext) + "|ngram_v2"
        ).encode("ascii")
    ).hexdigest()

    if not RESULTS_PATH.exists():
        return []

    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Warning: best_results.json could not be read.")
        return []

    entry = data.get(fingerprint, {})

    # Не загружаем результаты, рассчитанные старой моделью.
    if entry.get("model_version") != "ngram_v2":
        return []

    return entry.get("results", [])

def save_best_results(ciphertext, results):
    fingerprint = hashlib.sha256(
    (
            normalize_text(ciphertext) + "|ngram_v2"
        ).encode("ascii")
    ).hexdigest()

    data = {}

    if RESULTS_PATH.exists():
        try:
            with open(RESULTS_PATH, "r", encoding="utf-8") as file:
                data = json.load(file)

        except (json.JSONDecodeError, OSError):
            print("Warning: old results file could not be read.")

    data[fingerprint] = {
        "ciphertext": ciphertext,
        "model_version": "ngram_v2",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "results": results
    }

    temporary_path = RESULTS_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    temporary_path.replace(RESULTS_PATH)

def merge_candidates(existing, new, top_candidates):
    merged = {}

    for item in existing + new:
        plaintext = item.get("plaintext", "")

        if not plaintext:
            continue

        # Принимаем только результаты новой модели.
        if "language_score" not in item:
            continue

        previous = merged.get(plaintext)

        if previous is None or item["score"] > previous["score"]:
            merged[plaintext] = item

    ranked = sorted(
        merged.values(),
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked[:top_candidates]

def solve_short_text(
    ciphertext,
    restarts=100,
    iterations=10000,
    top_candidates=5,
    use_saved_results=True
):
    letters = normalize_text(ciphertext)

    if len(letters) < 4:
        raise ValueError(
            "Text must contain at least 4 English letters."
        )

    saved_results = (
    load_saved_results(ciphertext)
    if use_saved_results
    else []
)

    candidates = []

    hypothesis = frequency_hypothesis(ciphertext)

    frequency_key = "".join(
    hypothesis[char]
    for char in ALPHABET
)

    assert len(frequency_key) == 26
    assert len(set(frequency_key)) == 26

    candidates.append(frequency_key)

    for _ in range(restarts):
        candidates.append(random_key())

    current_results = []

    for index, initial_key in enumerate(candidates, start=1):
        result = search_candidate(
            ciphertext,
            initial_key,
            iterations=iterations
        )

        current_results.append(result)

        if index % 10 == 0:
            current_best = max(
                current_results,
                key=lambda item: item["score"]
            )

            print(
                f"Candidates: {index}/{len(candidates)} "
                f"| Best this run: {current_best['score']:.2f}"
            )

    best_results = merge_candidates(
        saved_results,
        current_results,
        top_candidates
    )

    if use_saved_results:
        save_best_results(ciphertext, best_results)

    print(
        "\nSaved best results:",
        RESULTS_PATH
    )

    return best_results


if __name__ == "__main__":
    print("\n--- WORD PATTERN TEST ---")

    for item in analyze_pattern_matches("NOON TREE CICADA"):
        print("Word:", item["word"])
        print("Pattern:", item["pattern"])
        print("Matches:", item["matches"][:15])

    print("Exact:", dictionary_score("THE PHE TITALA"))
    print(
        "Approximate:",
        approximate_dictionary_score("THE PHE TITALA")
    )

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

    results = solve_short_text(ciphertext)

    for index, result in enumerate(results, start=1):
        print(f"\n--- CANDIDATE {index} ---")
        print("Key:", result["key"])
        print("Score:", round(result["score"], 2))
        print("Bigram:", round(result["bigram_score"], 2))
        print("Trigram:", round(result["trigram_score"], 2))
        print("Quadgram:", round(result["quadgram_score"], 2))
        print("Language:", round(result["language_score"], 2))
        print(
            "Dictionary:",
            round(result["dictionary_score"] * 100, 2),
            "%"
        )
        print("Text:", result["plaintext"])