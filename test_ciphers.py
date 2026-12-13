from analysis_engine import analyze_text


def caesar_encrypt(text, shift):
    result = []

    for char in text.upper():
        if "A" <= char <= "Z":
            position = ord(char) - ord("A")
            new_position = (position + shift) % 26
            result.append(chr(new_position + ord("A")))
        else:
            result.append(char)

    return "".join(result)


def caesar_decrypt(text, shift):
    return caesar_encrypt(text, -shift)


# Known test
original_text = "THE CICADA RESEARCH ENGINE"
shift = 3

encrypted_text = caesar_encrypt(original_text, shift)
decrypted_text = caesar_decrypt(encrypted_text, shift)

print("Original:", original_text)
print("Encrypted:", encrypted_text)
print("Decrypted:", decrypted_text)

print("\nDecryption successful:", original_text == decrypted_text)

print("\nAnalysis of decrypted text:")
analysis = analyze_text(decrypted_text)
print(analysis)
print("\n--- Caesar brute-force test ---")

found_shift = None

for candidate_shift in range(26):
    candidate_text = caesar_decrypt(
        encrypted_text,
        candidate_shift
    )

    if candidate_text == original_text:
        found_shift = candidate_shift
        print("Correct shift found:", candidate_shift)
        print("Recovered text:", candidate_text)
        break

if found_shift is None:
    print("No correct shift found.")

print("Expected shift:", shift)
print("Test passed:", found_shift == shift)