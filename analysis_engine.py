
from collections import Counter
from math import log2

from gematria import RUNE_TO_INDEX, contains_runes


# =====================================
# CICADA CRYPTANALYSIS ENGINE
# Version 0.5.0
# =====================================


def normalize_text(text):
    """
    Для рунических текстов Liber Primus оставляет только руны Gematria Primus
    (исключая разделители слов '-', '.', '/', '•', чтобы они не искажали IC и периоды).
    Для обычных текстов удаляет пробелы и переносы строк.
    """
    if contains_runes(text):
        return "".join(ch for ch in text if ch in RUNE_TO_INDEX)
    return "".join(text.split())


def character_frequency(text):
    text = normalize_text(text)

    if not text:
        return {}

    counts = Counter(text)
    total = len(text)

    return {
        char: {
            "count": count,
            "percentage": round(count / total * 100, 3)
        }
        for char, count in counts.most_common()
    }


def index_of_coincidence(text):
    text = normalize_text(text)
    n = len(text)

    if n < 2:
        return 0.0

    counts = Counter(text)

    numerator = sum(
        count * (count - 1)
        for count in counts.values()
    )

    return round(numerator / (n * (n - 1)), 6)


def entropy(text):
    text = normalize_text(text)

    if not text:
        return 0.0

    counts = Counter(text)
    total = len(text)

    result = 0.0

    for count in counts.values():
        probability = count / total
        result -= probability * log2(probability)

    return round(result, 6)


def repeated_sequences(text, min_length=3, max_length=12):
    text = normalize_text(text)
    results = Counter()

    max_length = min(max_length, len(text))

    for length in range(min_length, max_length + 1):
        for i in range(len(text) - length + 1):
            sequence = text[i:i + length]
            results[sequence] += 1

    return {
        sequence: count
        for sequence, count in results.most_common(50)
        if count > 1
    }


def column_index_of_coincidence(text, period):
    """Разбивает текст на столбцы с заданным периодом."""

    columns = [
        text[i::period]
        for i in range(period)
    ]

    values = [
        index_of_coincidence(column)
        for column in columns
        if len(column) >= 2
    ]

    if not values:
        return 0.0

    return round(sum(values) / len(values), 6)


def period_analysis(text, max_period=20):
    """Проверяет возможные периоды по среднему IC столбцов."""

    text = normalize_text(text)

    if len(text) < 4:
        return []

    max_period = min(max_period, len(text) // 2)

    results = []

    for period in range(1, max_period + 1):
        value = column_index_of_coincidence(text, period)

        results.append({
            "period": period,
            "average_ic": value
        })

    return sorted(
        results,
        key=lambda item: item["average_ic"],
        reverse=True
    )


def autocorrelation(text, max_shift=30):
    """Считает совпадения символов при разных сдвигах."""

    text = normalize_text(text)

    if len(text) < 2:
        return []

    max_shift = min(max_shift, len(text) - 1)

    results = []

    for shift in range(1, max_shift + 1):

        matches = sum(
            1
            for i in range(len(text) - shift)
            if text[i] == text[i + shift]
        )

        comparisons = len(text) - shift

        percentage = matches / comparisons * 100

        results.append({
            "shift": shift,
            "matches": matches,
            "percentage": round(percentage, 3)
        })

    return results


def analyze_text(text):
    """Полный статистический анализ текста."""

    clean_text = normalize_text(text)

    return {
        "character_count": len(clean_text),

        "unique_characters": len(set(clean_text)),

        "frequency": character_frequency(clean_text),

        "index_of_coincidence": index_of_coincidence(clean_text),

        "entropy": entropy(clean_text),

        "repeated_sequences": repeated_sequences(clean_text),

        "period_analysis": period_analysis(clean_text),

        "autocorrelation": autocorrelation(clean_text)
    }
