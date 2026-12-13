def atbash_encrypt(text):
    result = []

    for char in text.upper():
        if "A" <= char <= "Z":
            position = ord(char) - ord("A")
            mirrored_position = 25 - position

            result.append(chr(mirrored_position + ord("A")))
        else:
            result.append(char)

    return "".join(result)


def atbash_decrypt(text):
    # Атбаш симметричен: шифрование и расшифровка одинаковы.
    return atbash_encrypt(text)


# Known test
original_text = "THE CICADA RESEARCH ENGINE"

encrypted_text = atbash_encrypt(original_text)
decrypted_text = atbash_decrypt(encrypted_text)

print("Original:", original_text)
print("Encrypted:", encrypted_text)
print("Decrypted:", decrypted_text)

print("\nDecryption successful:", original_text == decrypted_text)