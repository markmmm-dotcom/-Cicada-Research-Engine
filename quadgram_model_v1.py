
import math
from pathlib import Path
from collections import Counter


DATA_PATH = Path(__file__).parent / "data" / "english_quadgrams.txt"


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

    return log_probabilities, floor


QUADGRAM_LOG_PROBS, FLOOR_SCORE = load_quadgrams()


def score_quadgrams(text):
    text = "".join(
        char for char in text.upper()
        if "A" <= char <= "Z"
    )

    if len(text) < 4:
        return FLOOR_SCORE

    score = 0.0

    for i in range(len(text) - 3):
        gram = text[i:i + 4]
        score += QUADGRAM_LOG_PROBS.get(gram, FLOOR_SCORE)

    return score


if __name__ == "__main__":
    print("Loaded quadgrams:", len(QUADGRAM_LOG_PROBS))
    print("English sample:", score_quadgrams(
        "THE CICADA RESEARCH ENGINE"
    ))
    print("Random sample:", score_quadgrams(
        "QZXVJ KPWRT XQZV"
    ))
