
import math
from pathlib import Path
from collections import Counter


DATA_PATH = (
    Path(__file__).parent
    / "data"
    / "english_quadgrams.txt"
)


def normalize_text(text):
    return "".join(
        char for char in text.upper()
        if "A" <= char <= "Z"
    )


def load_quadgrams():
    counts = {}

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.split()

            if len(parts) != 2:
                continue

            gram, count = parts

            if len(gram) != 4 or not gram.isalpha():
                continue

            counts[gram.upper()] = int(count)

    if not counts:
        raise ValueError("No quadgram data was loaded.")

    total = sum(counts.values())

    floor = math.log10(0.01 / total)

    log_probabilities = {
        gram: math.log10(count / total)
        for gram, count in counts.items()
    }

    return log_probabilities, floor, counts


(
    QUADGRAM_LOG_PROBS,
    QUADGRAM_FLOOR,
    QUADGRAM_COUNTS
) = load_quadgrams()


def build_ngram_model(quadgram_counts, size):
    counts = Counter()

    for quadgram, frequency in quadgram_counts.items():
        for i in range(5 - size):
            ngram = quadgram[i:i + size]
            counts[ngram] += frequency

    if not counts:
        raise ValueError(
            f"No {size}-gram data was generated."
        )

    total = sum(counts.values())

    floor = math.log10(0.01 / total)

    log_probabilities = {
        gram: math.log10(count / total)
        for gram, count in counts.items()
    }

    return log_probabilities, floor


BIGRAM_LOG_PROBS, BIGRAM_FLOOR = build_ngram_model(
    QUADGRAM_COUNTS, 2
)

TRIGRAM_LOG_PROBS, TRIGRAM_FLOOR = build_ngram_model(
    QUADGRAM_COUNTS, 3
)


def score_ngrams(text, model, floor, size):
    text = normalize_text(text)

    if len(text) < size:
        return floor

    score = 0.0
    count = len(text) - size + 1

    for i in range(count):
        gram = text[i:i + size]
        score += model.get(gram, floor)

    return score / count


def score_quadgrams(text):
    text = normalize_text(text)

    if len(text) < 4:
        return QUADGRAM_FLOOR

    score = 0.0
    count = len(text) - 3

    for i in range(count):
        gram = text[i:i + 4]
        score += QUADGRAM_LOG_PROBS.get(
            gram,
            QUADGRAM_FLOOR
        )

    return score / count


def score_bigrams(text):
    return score_ngrams(
        text,
        BIGRAM_LOG_PROBS,
        BIGRAM_FLOOR,
        2
    )


def score_trigrams(text):
    return score_ngrams(
        text,
        TRIGRAM_LOG_PROBS,
        TRIGRAM_FLOOR,
        3
    )


def score_language_model(text):
    bigram = score_bigrams(text)
    trigram = score_trigrams(text)
    quadgram = score_quadgrams(text)

    combined = (
        bigram * 0.15
        + trigram * 0.25
        + quadgram * 0.60
    )

    return {
        "bigram_score": bigram,
        "trigram_score": trigram,
        "quadgram_score": quadgram,
        "combined_score": combined
    }


if __name__ == "__main__":
    english_sample = "THE CICADA RESEARCH ENGINE"
    random_sample = "QZXVJ KPWRT XQZV"

    print("Loaded quadgrams:", len(QUADGRAM_LOG_PROBS))
    print("Loaded bigrams:", len(BIGRAM_LOG_PROBS))
    print("Loaded trigrams:", len(TRIGRAM_LOG_PROBS))

    print("\n--- ENGLISH SAMPLE ---")
    print(score_language_model(english_sample))

    print("\n--- RANDOM SAMPLE ---")
    print(score_language_model(random_sample))
