
# =====================================
# CICADA RESEARCH ENGINE
# GEMATRIA PRIMUS MODULE
# Version 0.1.0
# =====================================

GEMATRIA = [
    {"index": 0,  "rune": "ᚠ", "letters": "F",     "prime": 2},
    {"index": 1,  "rune": "ᚢ", "letters": "U/V",   "prime": 3},
    {"index": 2,  "rune": "ᚦ", "letters": "TH",    "prime": 5},
    {"index": 3,  "rune": "ᚩ", "letters": "O",     "prime": 7},
    {"index": 4,  "rune": "ᚱ", "letters": "R",     "prime": 11},
    {"index": 5,  "rune": "ᚳ", "letters": "C/K",   "prime": 13},
    {"index": 6,  "rune": "ᚷ", "letters": "G",     "prime": 17},
    {"index": 7,  "rune": "ᚹ", "letters": "W",     "prime": 19},
    {"index": 8,  "rune": "ᚻ", "letters": "H",     "prime": 23},
    {"index": 9,  "rune": "ᚾ", "letters": "N",     "prime": 29},
    {"index": 10, "rune": "ᛁ", "letters": "I",     "prime": 31},
    {"index": 11, "rune": "ᛄ", "letters": "J", "prime": 37},
    {"index": 12, "rune": "ᛇ", "letters": "EO",    "prime": 41},
    {"index": 13, "rune": "ᛈ", "letters": "P",     "prime": 43},
    {"index": 14, "rune": "ᛉ", "letters": "X",     "prime": 47},
    {"index": 15, "rune": "ᛋ", "letters": "S/Z",   "prime": 53},
    {"index": 16, "rune": "ᛏ", "letters": "T",     "prime": 59},
    {"index": 17, "rune": "ᛒ", "letters": "B",     "prime": 61},
    {"index": 18, "rune": "ᛖ", "letters": "E",     "prime": 67},
    {"index": 19, "rune": "ᛗ", "letters": "M",     "prime": 71},
    {"index": 20, "rune": "ᛚ", "letters": "L",     "prime": 73},
    {"index": 21, "rune": "ᛝ", "letters": "NG/ING","prime": 79},
    {"index": 22, "rune": "ᛟ", "letters": "OE",    "prime": 83},
    {"index": 23, "rune": "ᛞ", "letters": "D",     "prime": 89},
    {"index": 24, "rune": "ᚪ", "letters": "A",     "prime": 97},
    {"index": 25, "rune": "ᚫ", "letters": "AE",    "prime": 101},
    {"index": 26, "rune": "ᚣ", "letters": "Y",     "prime": 103},
    {"index": 27, "rune": "ᛡ", "letters": "IA/IO", "prime": 107},
    {"index": 28, "rune": "ᛠ", "letters": "EA",    "prime": 109},
]

MODULUS = 29

# Common Unicode variants found in real Liber Primus transcription files
RUNE_ALIASES = {
    "ᛂ": "ᛄ",  # J (U+16C2 -> U+16C4)
    "ᛊ": "ᛋ",  # S/Z
    "ᛜ": "ᛝ",  # NG/ING
    "ᚼ": "ᚻ",  # H
    "ᚴ": "ᚳ",  # C/K
    "ᚸ": "ᚷ",  # G
    "ᚤ": "ᚣ",  # Y
}

RUNE_TO_INDEX = {
    item["rune"]: item["index"]
    for item in GEMATRIA
}
for _alias, _canonical in RUNE_ALIASES.items():
    RUNE_TO_INDEX[_alias] = RUNE_TO_INDEX[_canonical]

RUNE_TO_PRIME = {
    item["rune"]: item["prime"]
    for item in GEMATRIA
}
for _alias, _canonical in RUNE_ALIASES.items():
    RUNE_TO_PRIME[_alias] = RUNE_TO_PRIME[_canonical]

INDEX_TO_RUNE = {
    item["index"]: item["rune"]
    for item in GEMATRIA
}

INDEX_TO_LETTERS = {
    item["index"]: item["letters"]
    for item in GEMATRIA
}

# Primary Latin transliteration for each Gematria Primus rune (index 0..28)
INDEX_TO_PRIMARY_LATIN = {
    item["index"]: item["letters"].split("/")[0]
    for item in GEMATRIA
}

RUNE_TO_PRIMARY_LATIN = {
    item["rune"]: item["letters"].split("/")[0]
    for item in GEMATRIA
}
for _alias, _canonical in RUNE_ALIASES.items():
    RUNE_TO_PRIMARY_LATIN[_alias] = RUNE_TO_PRIMARY_LATIN[_canonical]

# Expected English rune frequencies in Gematria Primus index space (0..28)
# Derived from standard English digraph/monograph frequencies mapped to Futhorc
ENGLISH_RUNE_FREQUENCIES = [
    0.0225,  # 0  ᚠ F
    0.0375,  # 1  ᚢ U/V
    0.0310,  # 2  ᚦ TH
    0.0710,  # 3  ᚩ O
    0.0600,  # 4  ᚱ R
    0.0365,  # 5  ᚳ C/K
    0.0145,  # 6  ᚷ G
    0.0230,  # 7  ᚹ W
    0.0315,  # 8  ᚻ H
    0.0615,  # 9  ᚾ N
    0.0610,  # 10 ᛁ I
    0.0016,  # 11 ᛄ J
    0.0018,  # 12 ᛇ EO
    0.0195,  # 13 ᛈ P
    0.0016,  # 14 ᛉ X
    0.0645,  # 15 ᛋ S/Z
    0.0630,  # 16 ᛏ T
    0.0150,  # 17 ᛒ B
    0.1180,  # 18 ᛖ E
    0.0245,  # 19 ᛗ M
    0.0405,  # 20 ᛚ L
    0.0135,  # 21 ᛝ NG/ING
    0.0010,  # 22 ᛟ OE
    0.0425,  # 23 ᛞ D
    0.0740,  # 24 ᚪ A
    0.0008,  # 25 ᚫ AE
    0.0195,  # 26 ᚣ Y
    0.0055,  # 27 ᛡ IA/IO
    0.0082,  # 28 ᛠ EA
]

# All Latin tokens mapped to their Gematria Primus index (longest tokens matched first)
LATIN_TOKEN_TO_INDEX = {}
for _item in GEMATRIA:
    for _token in _item["letters"].split("/"):
        LATIN_TOKEN_TO_INDEX[_token.upper()] = _item["index"]

# Common orthographic aliases used in Liber Primus transcriptions
LATIN_TOKEN_TO_INDEX.setdefault("Q", LATIN_TOKEN_TO_INDEX["C"])
LATIN_TOKEN_TO_INDEX.setdefault("V", LATIN_TOKEN_TO_INDEX["U"])
LATIN_TOKEN_TO_INDEX.setdefault("K", LATIN_TOKEN_TO_INDEX["C"])
LATIN_TOKEN_TO_INDEX.setdefault("Z", LATIN_TOKEN_TO_INDEX["S"])

_SORTED_LATIN_TOKENS = sorted(
    LATIN_TOKEN_TO_INDEX.keys(),
    key=len,
    reverse=True
)

# Common Liber Primus word/clause punctuation separators
RUNE_SEPARATORS = {"-", "•", "·", ".", "⊹", "/", "\n", "\r", "\t", " "}


def is_prime(n):
    """Returns True if n is a prime integer."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def generate_primes(count):
    """Generates the first `count` prime numbers."""
    primes = []
    candidate = 2
    while len(primes) < count:
        if is_prime(candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def runes_to_latin(text, preserve_separators=True):
    """Transliterates Gematria Primus runes into Latin letters."""
    output = []
    for char in text:
        if char in RUNE_TO_PRIMARY_LATIN:
            output.append(RUNE_TO_PRIMARY_LATIN[char])
        elif preserve_separators:
            if char in ("-", "•", "·"):
                output.append(" ")
            elif char in ("/", "⊹"):
                output.append(". ")
            elif char == "\n":
                output.append("\n")
            elif char.isspace():
                output.append(" ")
            else:
                output.append(char)
    result = "".join(output)
    if preserve_separators:
        lines = [" ".join(line.split()) for line in result.splitlines()]
        return "\n".join(lines).strip()
    return result


def indices_to_latin(indices):
    """Converts a sequence of Gematria indices (0-28) into Latin letters."""
    return "".join(INDEX_TO_PRIMARY_LATIN[index % MODULUS] for index in indices)


def latin_to_indices(text):
    """Encodes Latin text into Gematria Primus indices using longest-match digraphs."""
    upper = text.upper()
    indices = []
    i = 0
    length = len(upper)
    while i < length:
        if not ("A" <= upper[i] <= "Z"):
            i += 1
            continue
        matched = False
        for token in _SORTED_LATIN_TOKENS:
            if upper.startswith(token, i):
                indices.append(LATIN_TOKEN_TO_INDEX[token])
                i += len(token)
                matched = True
                break
        if not matched:
            i += 1
    return indices


def latin_to_runes(text):
    """Encodes Latin text into Gematria Primus runes."""
    return indices_to_runes(latin_to_indices(text))


def contains_runes(text):
    """Returns True if text contains at least one Gematria Primus rune."""
    return any(char in RUNE_TO_INDEX for char in text)


def convert_to_indices(text):
    """Converts known runes into indices.
    Unknown characters are reported separately.
    """

    indices = []
    unknown = []

    for position, char in enumerate(text):
        if char in RUNE_TO_INDEX:
            indices.append(RUNE_TO_INDEX[char])
        elif char.isspace():
            continue
        else:
            unknown.append({
                "position": position,
                "character": char
            })

    return {
        "indices": indices,
        "unknown": unknown
    }


def convert_to_primes(text):
    """Converts known runes into prime values."""

    values = []
    unknown = []

    for position, char in enumerate(text):
        if char in RUNE_TO_PRIME:
            values.append(RUNE_TO_PRIME[char])
        elif char.isspace():
            continue
        else:
            unknown.append({
                "position": position,
                "character": char
            })

    return {
        "values": values,
        "unknown": unknown
    }


def indices_to_runes(indices):
    """Converts valid indices (0-28) back into runes."""

    result = []

    for index in indices:
        if index not in INDEX_TO_RUNE:
            raise ValueError(f"Invalid Gematria index: {index}")

        result.append(INDEX_TO_RUNE[index])

    return "".join(result)


def gematria_sum(text):
    """Calculates the sum of prime values."""

    result = convert_to_primes(text)

    return {
        "sum": sum(result["values"]),
        "values": result["values"],
        "unknown": result["unknown"]
    }


def get_alphabet():
    """Returns the complete Gematria Primus table."""

    return GEMATRIA.copy()
