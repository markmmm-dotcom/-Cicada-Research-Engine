
from pathlib import Path
from wordfreq import top_n_list

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_FILE = DATA_DIR / "english_words.txt"

DATA_DIR.mkdir(exist_ok=True)

words = top_n_list("en", 50000)

clean_words = sorted({
    word.upper()
    for word in words
    if word.isascii()
    and word.isalpha()
    and 2 <= len(word) <= 30
})

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(clean_words))

print("Dictionary generated!")
print("Words:", len(clean_words))
print("File:", OUTPUT_FILE)
