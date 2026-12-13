def vigenere_encrypt(text, key):
    result = []
    key = key.upper()
    key_index = 0

    for char in text.upper():
        if "A" <= char <= "Z":
            shift = ord(key[key_index % len(key)]) - ord("A")
            position = ord(char) - ord("A")

            encrypted = (position + shift) % 26
            result.append(chr(encrypted + ord("A")))

            key_index += 1
        else:
            result.append(char)

    return "".join(result)


def vigenere_decrypt(text, key):
    result = []
    key = key.upper()
    key_index = 0

    for char in text.upper():
        if "A" <= char <= "Z":
            shift = ord(key[key_index % len(key)]) - ord("A")
            position = ord(char) - ord("A")

            decrypted = (position - shift) % 26
            result.append(chr(decrypted + ord("A")))

            key_index += 1
        else:
            result.append(char)

    return "".join(result)


# Known test
original_text = "THE CICADA RESEARCH ENGINE"
key = "RAVEN"

encrypted_text = vigenere_encrypt(original_text, key)
decrypted_text = vigenere_decrypt(encrypted_text, key)

print("Original:", original_text)
print("Key:", key)
print("Encrypted:", encrypted_text)
print("Decrypted:", decrypted_text)

print("\nDecryption successful:", original_text == decrypted_text)
print("\n--- Vigenere key length analysis ---")

long_text = (
    "THE CICADA RESEARCH ENGINE IS DESIGNED "
    "TO STUDY UNKNOWN CIPHERS AND SEARCH FOR "
    "HIDDEN PATTERNS IN ENCRYPTED MESSAGES "
) * 5

long_key = "RAVEN"

long_encrypted = vigenere_encrypt(long_text, long_key)

print("Original length:", len(long_text))
print("Encrypted length:", len(long_encrypted))
print("Key used:", long_key)
print("Encrypted sample:", long_encrypted[:100])
def calculate_ic(text):
    text = "".join(
        char for char in text.upper()
        if "A" <= char <= "Z"
    )

    n = len(text)

    if n < 2:
        return 0

    frequencies = {}

    for char in text:
        frequencies[char] = frequencies.get(char, 0) + 1

    numerator = sum(
        count * (count - 1)
        for count in frequencies.values()
    )

    return numerator / (n * (n - 1))


def find_key_lengths(ciphertext, max_length=12):
    letters = "".join(
        char for char in ciphertext.upper()
        if "A" <= char <= "Z"
    )

    results = []

    for key_length in range(1, max_length + 1):
        columns = [
            letters[i::key_length]
            for i in range(key_length)
        ]

        valid_columns = [
            calculate_ic(column)
            for column in columns
            if len(column) >= 2
        ]

        average_ic = (
            sum(valid_columns) / len(valid_columns)
            if valid_columns else 0
        )

        results.append({
            "key_length": key_length,
            "average_ic": round(average_ic, 5)
        })

    return sorted(
        results,
        key=lambda item: item["average_ic"],
        reverse=True
    )


print("\n--- Automatic Vigenere key length detection ---")

length_results = find_key_lengths(long_encrypted)

for result in length_results:
    print(
        f"Length: {result['key_length']} | "
        f"Average IC: {result['average_ic']}"
    )
    from collections import Counter
import string


def find_vigenere_key(ciphertext, key_length):
    letters = "".join(
        char for char in ciphertext.upper()
        if "A" <= char <= "Z"
    )

    alphabet = string.ascii_uppercase

    # Частоты английских букв
    english_frequencies = {
        "A": 0.0817, "B": 0.0149, "C": 0.0278,
        "D": 0.0425, "E": 0.1270, "F": 0.0223,
        "G": 0.0202, "H": 0.0609, "I": 0.0697,
        "J": 0.0015, "K": 0.0077, "L": 0.0403,
        "M": 0.0241, "N": 0.0675, "O": 0.0751,
        "P": 0.0193, "Q": 0.0010, "R": 0.0599,
        "S": 0.0633, "T": 0.0906, "U": 0.0276,
        "V": 0.0098, "W": 0.0236, "X": 0.0015,
        "Y": 0.0197, "Z": 0.0007
    }

    key = []

    for position in range(key_length):
        column = letters[position::key_length]
        best_shift = 0
        best_score = float("-inf")

        for shift in range(26):
            decrypted = "".join(
                alphabet[
                    (alphabet.index(char) - shift) % 26
                ]
                for char in column
            )

            counts = Counter(decrypted)
            total = len(decrypted)

            score = sum(
                counts[char] * english_frequencies[char]
                for char in alphabet
            ) / total

            if score > best_score:
                best_score = score
                best_shift = shift

        key.append(alphabet[best_shift])

    return "".join(key)


print("\n--- Automatic Vigenere key recovery ---")

recovered_key = find_vigenere_key(long_encrypted, 5)

print("Recovered key:", recovered_key)
print("Expected key:", long_key)
print("Key recovery successful:", recovered_key == long_key)

print(
    "Recovered plaintext:",
    vigenere_decrypt(long_encrypted, recovered_key)[:100]
)