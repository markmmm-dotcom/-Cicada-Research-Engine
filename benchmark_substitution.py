
import random
import time

from substitution_analysis import (
    crack_substitution,
    decrypt_with_key,
    random_key
)
from test_substitution import substitution_encrypt


TEST_TEXTS = {
    "Short": (
        "THE CICADA RESEARCH ENGINE STUDIES CIPHERS."
    ),

    "Medium": (
        "THE CICADA RESEARCH ENGINE IS DESIGNED TO STUDY "
        "UNKNOWN CIPHERS AND SEARCH FOR HIDDEN PATTERNS. "
        "CRYPTOGRAPHY REQUIRES CAREFUL ANALYSIS AND "
        "REPEATED EXPERIMENTS."
    ),

    "Long": (
        "THE CICADA RESEARCH ENGINE IS DESIGNED TO STUDY "
        "UNKNOWN CIPHERS AND SEARCH FOR HIDDEN PATTERNS. "
        "CRYPTOGRAPHY REQUIRES CAREFUL ANALYSIS AND "
        "REPEATED EXPERIMENTS. EVERY HYPOTHESIS MUST BE "
        "TESTED BEFORE IT CAN BE ACCEPTED. "
        "SCIENTIFIC RESEARCH REQUIRES PATIENCE AND "
        "CAREFUL VERIFICATION OF EVERY RESULT. "
    ) * 5
}


def normalize(text):
    return "".join(
        char for char in text.upper()
        if char.isalpha()
    )


def calculate_accuracy(original, decrypted):
    original = normalize(original)
    decrypted = normalize(decrypted)

    if len(original) != len(decrypted):
        return 0.0

    if not original:
        return 100.0

    correct = sum(
        a == b
        for a, b in zip(original, decrypted)
    )

    return correct / len(original) * 100


def run_benchmark(
    restarts=30,
    iterations=20000,
    tests_per_category=3
):
    results = []

    random.seed(12345)

    for category, original_text in TEST_TEXTS.items():

        print(f"\n--- {category} text tests ---")

        for test_number in range(1, tests_per_category + 1):

            key = random_key()

            ciphertext = substitution_encrypt(original_text)

            # Encrypt using the generated random key.
            mapping = dict(zip(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                key
            ))

            ciphertext = "".join(
                mapping.get(char, char)
                for char in original_text.upper()
            )

            start_time = time.perf_counter()

            result = crack_substitution(
                ciphertext,
                restarts=restarts,
                iterations=iterations
            )

            elapsed = time.perf_counter() - start_time

            accuracy = calculate_accuracy(
                original_text,
                result["plaintext"]
            )

            key_accuracy = calculate_accuracy(
                key,
                result["key"]
            )

            test_result = {
                "category": category,
                "test": test_number,
                "accuracy": accuracy,
                "key_accuracy": key_accuracy,
                "score": result["score"],
                "seconds": elapsed
            }

            results.append(test_result)

            print(
                f"Test {test_number}: "
                f"Text accuracy={accuracy:.2f}% | "
                f"Key accuracy={key_accuracy:.2f}% | "
                f"Time={elapsed:.2f}s"
            )

    print("\n========== BENCHMARK SUMMARY ==========")

    for category in TEST_TEXTS:

        category_results = [
            item for item in results
            if item["category"] == category
        ]

        average_accuracy = sum(
            item["accuracy"] for item in category_results
        ) / len(category_results)

        average_key_accuracy = sum(
            item["key_accuracy"] for item in category_results
        ) / len(category_results)

        average_time = sum(
            item["seconds"] for item in category_results
        ) / len(category_results)

        print(f"\n{category}:")
        print(f"Text accuracy: {average_accuracy:.2f}%")
        print(f"Key accuracy: {average_key_accuracy:.2f}%")
        print(f"Average time: {average_time:.2f}s")

    return results


if __name__ == "__main__":
    run_benchmark()
