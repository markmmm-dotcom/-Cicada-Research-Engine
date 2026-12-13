
from pathlib import Path
import re

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

SOURCE_FILE = DATA_DIR / "english_words.txt"
OUTPUT_FILE = DATA_DIR / "english_words_clean.txt"
REVIEW_FILE = DATA_DIR / "english_words_review.txt"

# Words that are useful but may be names, abbreviations
# or ambiguous entries. Keep them for manual review.
SUSPICIOUS_SHORT_WORDS = {
    "AA", "AAA", "AAAA", "AAC", "AAM",
    "AAR", "AAP", "AAS", "AAU", "ABB",
    "ABD", "ABI", "ABM", "ABN"
}


def is_valid_word(word):
    if not re.fullmatch(r"[A-Z]+", word):
        return False

    if len(word) < 2:
        return False

    if word in SUSPICIOUS_SHORT_WORDS:
        return False

    return True


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    with open(SOURCE_FILE, "r", encoding="utf-8") as file:
        words = {
            line.strip().upper()
            for line in file
            if line.strip()
        }

    clean_words = sorted(
        word for word in words
        if is_valid_word(word)
    )

    review_words = sorted(
        word for word in words
        if word in SUSPICIOUS_SHORT_WORDS
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(clean_words))

    with open(REVIEW_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(review_words))

    print("Dictionary cleaning complete!")
    print("Original words:", len(words))
    print("Clean words:", len(clean_words))
    print("Review words:", len(review_words))
    print("Clean dictionary:", OUTPUT_FILE)
    print("Review list:", REVIEW_FILE)


if __name__ == "__main__":
    main()
