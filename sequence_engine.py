
from collections import Counter

from gematria import (
    convert_to_indices,
    convert_to_primes,
    INDEX_TO_RUNE,
)


MODULUS = 29


def centered_difference(value):
    """Convert a modulo-29 difference to the range -14..14."""
    value %= MODULUS

    if value > MODULUS // 2:
        value -= MODULUS

    return value


def find_repeated_sequences(sequence, min_length=2, max_length=5):
    """Find repeated consecutive blocks in a numeric sequence."""
    results = []

    max_length = min(max_length, len(sequence))

    for length in range(min_length, max_length + 1):
        counts = Counter(
            tuple(sequence[i:i + length])
            for i in range(len(sequence) - length + 1)
        )

        for block, count in counts.items():
            if count > 1:
                results.append({
                    "length": length,
                    "indices": list(block),
                    "runes": "".join(
                        INDEX_TO_RUNE[index] for index in block
                    ),
                    "occurrences": count,
                })

    results.sort(
        key=lambda item: (
            -item["length"],
            -item["occurrences"],
            item["indices"]
        )
    )

    return results


def analyze_periodicity(sequence, max_shift=20):
    """Measure exact symbol matches at different shifts."""
    results = []

    limit = min(max_shift, len(sequence) - 1)

    for shift in range(1, limit + 1):
        matches = sum(
            sequence[i] == sequence[i + shift]
            for i in range(len(sequence) - shift)
        )

        comparisons = len(sequence) - shift

        results.append({
            "shift": shift,
            "matches": matches,
            "comparisons": comparisons,
            "percentage": round(
                matches / comparisons * 100, 2
            ),
        })

    return results


def analyze_rune_sequence(text):
    """Analyze a Gematria Primus rune transcription."""

    conversion = convert_to_indices(text)
    indices = conversion["indices"]

    if not indices:
        return {
            "error": "No recognized runes found.",
            "unknown": conversion["unknown"],
        }

    primes = convert_to_primes(text)["values"]

    frequency = Counter(indices)

    distribution = []

    for index in range(MODULUS):
        count = frequency.get(index, 0)

        distribution.append({
            "index": index,
            "rune": INDEX_TO_RUNE[index],
            "count": count,
            "percentage": round(
                count / len(indices) * 100, 2
            ),
        })

    differences = [
        (indices[i + 1] - indices[i]) % MODULUS
        for i in range(len(indices) - 1)
    ]

    signed_differences = [
        centered_difference(value)
        for value in differences
    ]

    return {
        "rune_count": len(indices),
        "indices": indices,
        "prime_values": primes,
        "distribution": distribution,
        "difference_sequence": differences,
        "signed_differences": signed_differences,
        "difference_frequency": dict(
            sorted(Counter(differences).items())
        ),
        "repeated_sequences": find_repeated_sequences(indices),
        "periodicity": analyze_periodicity(indices),
        "unknown": conversion["unknown"],
    }
