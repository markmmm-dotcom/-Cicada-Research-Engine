import string

ALPHABET = string.ascii_uppercase

# Каждой букве соответствует другая буква
SUBSTITUTION_ALPHABET = "QWERTYUIOPASDFGHJKLZXCVBNM"


def substitution_encrypt(text):
    table = str.maketrans(
        ALPHABET,
        SUBSTITUTION_ALPHABET
    )
    return text.upper().translate(table)


def substitution_decrypt(text):
    table = str.maketrans(
        SUBSTITUTION_ALPHABET,
        ALPHABET
    )
    return text.upper().translate(table)


# Known test
original_text = "THE CICADA RESEARCH ENGINE"

encrypted_text = substitution_encrypt(original_text)
decrypted_text = substitution_decrypt(encrypted_text)

print("Original:", original_text)
print("Encrypted:", encrypted_text)
print("Decrypted:", decrypted_text)

print(
    "\nDecryption successful:",
    original_text == decrypted_text
)