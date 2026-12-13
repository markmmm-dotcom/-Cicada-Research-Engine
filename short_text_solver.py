import string
import random
import math
import re
import json
import hashlib

from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

from quadgram_model import (
    score_quadgrams,
    score_bigrams,
    score_trigrams,
    score_language_model,
    score_latin_codes_batch,
)


WORDLIST_PATH = (
    Path(__file__).parent
    / "data"
    / "english_words_clean.txt"
)

RESULTS_PATH = Path(__file__).parent / "best_results.json"

ALPHABET = string.ascii_uppercase

ENGLISH_FREQUENCIES = {
    "E": 12.70, "T": 9.06, "A": 8.17,
    "O": 7.51, "I": 6.97, "N": 6.75,
    "S": 6.33, "H": 6.09, "R": 5.99,
    "D": 4.25, "L": 4.03, "C": 2.78,
    "U": 2.76, "M": 2.41, "W": 2.36,
    "F": 2.23, "G": 2.02, "Y": 1.97,
    "P": 1.93, "B": 1.49, "V": 0.98,
    "K": 0.77, "J": 0.15, "X": 0.15,
    "Q": 0.10, "Z": 0.07
}

COMMON_BIGRAMS = [
    "TH", "HE", "IN", "ER", "AN", "RE",
    "ON", "AT", "EN", "ND", "TI", "ES",
    "OR", "TE", "OF", "ED", "IS", "IT"
]

COMMON_TRIGRAMS = [
    "THE", "AND", "ING", "HER", "ERE",
    "ENT", "THA", "NTH", "WAS", "ETH",
    "FOR", "HIS", "ATI", "ALL", "TER"
]


def word_pattern(word):
    mapping = {}
    result = []

    for char in word.upper():
        if char not in mapping:
            mapping[char] = len(mapping)

        result.append(mapping[char])

    return tuple(result)


def _word_rank_score(word):
    if zipf_frequency is not None:
        return zipf_frequency(word.lower(), "en")
    return 0.0


def load_dictionary():
    with open(WORDLIST_PATH, "r", encoding="utf-8") as file:
        words = {
            line.strip().upper()
            for line in file
            if line.strip()
        }

    # Ensure critical 1-letter English words & Cicada domain terms are present
    words.update({
        "A", "I", "CICADA", "PRIMUS", "GEMATRIA", "RUNES", "CIPHER", "CIPHERS",
        "TOTIENT", "INSTAR", "PILGRIM", "PARABLE", "KOAN", "DIVINITY",
    })

    grouped = {}
    by_pattern = {}

    for word in words:
        grouped.setdefault(len(word), set()).add(word)
        by_pattern.setdefault(word_pattern(word), []).append(word)

    # Sort each pattern bucket by real English usage frequency (highest first)
    if zipf_frequency is not None:
        for pat, bucket in by_pattern.items():
            bucket.sort(key=lambda w: zipf_frequency(w.lower(), "en"), reverse=True)
    else:
        for pat, bucket in by_pattern.items():
            bucket.sort()

    return words, grouped, by_pattern


ENGLISH_WORDS, WORDS_BY_LENGTH, WORDS_BY_PATTERN = load_dictionary()


def dictionary_score(text):
    words = re.findall(r"[A-Z]+", text.upper())

    if not words:
        return 0.0

    known_words = sum(
        word in ENGLISH_WORDS
        for word in words
    )

    return known_words / len(words)


def weighted_dictionary_score(text):
    """Rewards genuine common English words (via wordfreq) more than rare 2-letter noise."""
    words = re.findall(r"[A-Z]+", text.upper())
    if not words:
        return 0.0

    total_weight = 0.0
    matched_weight = 0.0
    for word in words:
        w_len = len(word)
        weight = float(w_len)
        total_weight += weight
        if word in ENGLISH_WORDS:
            if zipf_frequency is not None:
                zf = zipf_frequency(word.lower(), "en")
                # Common words (zipf >= 3.5) get full credit; very obscure words get partial credit
                factor = min(1.0, max(0.35, zf / 4.5))
            else:
                factor = 1.0
            matched_weight += weight * factor

    return matched_weight / total_weight if total_weight > 0 else 0.0


def approximate_dictionary_score(text):
    words = re.findall(r"[A-Z]+", text.upper())

    if not words:
        return 0.0

    total_score = 0.0
    cache = {}

    for word in words:
        if word in ENGLISH_WORDS:
            total_score += 1.0
            continue

        if word not in cache:
            matches = find_compatible_words(word)[:40]

            if matches:
                cache[word] = max(
                    SequenceMatcher(None, word, candidate).ratio()
                    for candidate in matches
                )
            else:
                cache[word] = 0.0

        total_score += cache[word]

    return total_score / len(words)


def normalize_text(text):
    return "".join(
        char for char in text.upper()
        if char in ALPHABET
    )


def analyze_word_patterns(text):
    words = re.findall(r"[A-Z]+", text.upper())
    return Counter(word_pattern(word) for word in words)


def find_pattern_matches(word):
    return set(WORDS_BY_PATTERN.get(word_pattern(word), ()))


def is_pattern_compatible(cipher_word, candidate_word):
    if len(cipher_word) != len(candidate_word):
        return False
    return word_pattern(cipher_word) == word_pattern(candidate_word)


def find_compatible_words(cipher_word):
    return list(WORDS_BY_PATTERN.get(word_pattern(cipher_word), ()))


def check_word_constraints(text):
    words = re.findall(r"[A-Z]+", text.upper())
    results = []

    for word in words:
        matches = find_compatible_words(word)
        results.append({
            "cipher_word": word,
            "pattern": word_pattern(word),
            "possible_words": matches,
            "candidate_count": len(matches)
        })

    return results


def analyze_pattern_matches(text):
    words = re.findall(r"[A-Z]+", text.upper())
    results = []

    for word in words:
        matches = find_pattern_matches(word)
        results.append({
            "word": word,
            "pattern": word_pattern(word),
            "matches": sorted(matches)
        })

    return results


def analyze_letter_frequency(text):
    letters = normalize_text(text)

    if not letters:
        return {}

    counts = Counter(letters)
    total = len(letters)

    return {
        letter: {
            "count": counts[letter],
            "percentage": round(counts[letter] / total * 100, 2)
        }
        for letter in ALPHABET
    }


def analyze_ngrams(text, size):
    letters = normalize_text(text)

    ngrams = [
        letters[i:i + size]
        for i in range(len(letters) - size + 1)
    ]

    return Counter(ngrams).most_common(20)


def frequency_hypothesis(ciphertext):
    cipher_counts = Counter(normalize_text(ciphertext))

    cipher_order = sorted(
        cipher_counts,
        key=cipher_counts.get,
        reverse=True
    )

    cipher_order += [
        char for char in ALPHABET
        if char not in cipher_counts
    ]

    english_order = sorted(
        ENGLISH_FREQUENCIES,
        key=ENGLISH_FREQUENCIES.get,
        reverse=True
    )

    return dict(zip(cipher_order, english_order))


def decrypt_with_key(text, key):
    table = str.maketrans(ALPHABET, key)
    return text.upper().translate(table)


def random_key():
    letters = list(ALPHABET)
    random.shuffle(letters)
    return "".join(letters)


def swap_key(key):
    letters = list(key)
    a, b = random.sample(range(26), 2)
    letters[a], letters[b] = letters[b], letters[a]
    return "".join(letters)


def score_candidate(text):
    language = score_language_model(text)
    dictionary = dictionary_score(text)
    weighted_dict = weighted_dictionary_score(text)

    return (
        language["combined_score"]
        + dictionary * 0.65
        + weighted_dict * 0.85
    )


def score_candidate_details(text):
    language = score_language_model(text)
    dictionary = dictionary_score(text)
    weighted_dict = weighted_dictionary_score(text)
    approximate = approximate_dictionary_score(text)

    base_score = (
        language["combined_score"]
        + dictionary * 0.65
        + weighted_dict * 0.85
    )
    overall_score = base_score + approximate * 0.25

    return {
        "score": base_score,
        "overall_score": overall_score,
        "bigram_score": language["bigram_score"],
        "trigram_score": language["trigram_score"],
        "quadgram_score": language["quadgram_score"],
        "language_score": language["combined_score"],
        "dictionary_score": dictionary,
        "weighted_dictionary_score": weighted_dict,
        "approximate_dictionary_score": approximate
    }


def _complete_partial_mapping(partial_map, ciphertext):
    """Completes a partial cipher->plain dict into a full 26-letter key string."""
    cipher_counts = Counter(normalize_text(ciphertext))
    remaining_cipher = sorted(
        [c for c in ALPHABET if c not in partial_map],
        key=lambda c: cipher_counts.get(c, 0),
        reverse=True,
    )
    used_plain = set(partial_map.values())
    remaining_plain = [
        p for p in sorted(ENGLISH_FREQUENCIES, key=ENGLISH_FREQUENCIES.get, reverse=True)
        if p not in used_plain
    ]
    full_map = dict(partial_map)
    for c, p in zip(remaining_cipher, remaining_plain):
        full_map[c] = p
    return "".join(full_map[c] for c in ALPHABET)


def hill_climb_2opt(ciphertext, initial_key, max_rounds=8):
    """
    Deterministic steepest-ascent 2-opt local search:
    tests swaps among active ciphertext letters until reaching a strict local optimum.
    """
    present_indices = [
        ALPHABET.index(c) for c in sorted(set(normalize_text(ciphertext)))
    ]
    if len(present_indices) < 2:
        return initial_key

    # Allow swapping any present cipher letter with any of the 26 alphabet slots
    # so unmapped plaintext letters can be pulled into the active key!
    current_key = list(initial_key)
    current_text = decrypt_with_key(ciphertext, "".join(current_key))
    current_score = score_candidate(current_text)

    for _ in range(max_rounds):
        best_swap = None
        best_score = current_score

        for i in present_indices:
            for j in range(26):
                if j == i:
                    continue
                # Avoid checking (i, j) and (j, i) twice when both are in present_indices
                if j in present_indices and j < i:
                    continue
                current_key[i], current_key[j] = current_key[j], current_key[i]
                cand_text = decrypt_with_key(ciphertext, "".join(current_key))
                cand_score = score_candidate(cand_text)
                if cand_score > best_score + 1e-9:
                    best_score = cand_score
                    best_swap = (i, j)
                current_key[i], current_key[j] = current_key[j], current_key[i]

        if best_swap is None:
            break

        i, j = best_swap
        current_key[i], current_key[j] = current_key[j], current_key[i]
        current_score = best_score

    return "".join(current_key)


def _is_consistent_assignment(cipher_word, plain_word, c2p, p2c):
    local_c2p = {}
    local_p2c = {}
    for c_ch, p_ch in zip(cipher_word, plain_word):
        mapped_p = c2p.get(c_ch) or local_c2p.get(c_ch)
        mapped_c = p2c.get(p_ch) or local_p2c.get(p_ch)
        if mapped_p is not None and mapped_p != p_ch:
            return False
        if mapped_c is not None and mapped_c != c_ch:
            return False
        local_c2p[c_ch] = p_ch
        local_p2c[p_ch] = c_ch
    return True


def solve_with_word_patterns(ciphertext, beam_width=40, max_words=18):
    """
    Beam-search Word-Pattern Constraint Satisfaction (CSP) solver.
    Exploits word boundaries + letter-repetition patterns + Zipf word frequency
    to solve short monoalphabetic substitutions with near-100% accuracy.
    """
    raw_words = re.findall(r"[A-Z]+", ciphertext.upper())
    if len(raw_words) < 2:
        return []

    unique_words = list(dict.fromkeys(raw_words))

    # Build candidate lists sorted by Zipf frequency for each unique cipher word
    word_candidates = {}
    for w in unique_words:
        matches = find_compatible_words(w)
        if matches:
            # Keep top 80 most common words for short words, top 120 for longer words
            cap = 120 if len(w) >= 4 else 60
            word_candidates[w] = matches[:cap]

    if not word_candidates:
        return []

    # Prioritize informative words: longer words with tight pattern constraints first
    ordered_words = sorted(
        word_candidates.keys(),
        key=lambda w: (
            len(word_candidates[w]) / max(1, len(set(w)) ** 2),
            -len(w),
            len(word_candidates[w]),
        ),
    )[:max_words]

    # Beam state: (cumulative_zipf_score, matched_count, c2p_dict, p2c_dict)
    beam = [(0.0, 0, {}, {})]

    for c_word in ordered_words:
        cands = word_candidates[c_word]
        next_beam = []
        seen_states = set()

        for state_score, matched_cnt, c2p, p2c in beam:
            expanded = 0
            for p_word in cands:
                if _is_consistent_assignment(c_word, p_word, c2p, p2c):
                    new_c2p = dict(c2p)
                    new_p2c = dict(p2c)
                    for c_ch, p_ch in zip(c_word, p_word):
                        new_c2p[c_ch] = p_ch
                        new_p2c[p_ch] = c_ch

                    sig = tuple(sorted(new_c2p.items()))
                    if sig not in seen_states:
                        seen_states.add(sig)
                        word_bonus = (_word_rank_score(p_word) + 2.0) * len(c_word)
                        next_beam.append(
                            (state_score + word_bonus, matched_cnt + 1, new_c2p, new_p2c)
                        )
                    expanded += 1
                    if expanded >= 12:
                        break

            # Allow skipping a word (handles proper nouns / OOV words / minor OCR errors)
            skip_sig = tuple(sorted(c2p.items()))
            if skip_sig not in seen_states:
                seen_states.add(skip_sig)
                next_beam.append((state_score - 1.5, matched_cnt, c2p, p2c))

        next_beam.sort(key=lambda item: (item[1], item[0]), reverse=True)
        beam = next_beam[:beam_width]

    # Complete top beam mappings and polish with deterministic 2-opt hill climbing
    keys = []
    seen_keys = set()
    for _, _, c2p, _ in beam[:12]:
        if not c2p:
            continue
        full_key = _complete_partial_mapping(c2p, ciphertext)
        polished = hill_climb_2opt(ciphertext, full_key, max_rounds=6)
        if polished not in seen_keys:
            seen_keys.add(polished)
            keys.append(polished)

    return keys


def search_candidate(
    ciphertext,
    initial_key,
    iterations=10000,
    temperature=15.0,
    cooling_rate=0.9995,
    use_overall_score=True
):
    def get_score(text):
        if use_overall_score:
            return score_candidate(text)
        language = score_language_model(text)
        return language["combined_score"] + dictionary_score(text) * 0.5

    current_key = initial_key
    current_text = decrypt_with_key(ciphertext, current_key)
    current_score = get_score(current_text)

    best_key = current_key
    best_text = current_text
    best_score = current_score

    for _ in range(iterations):
        candidate_key = swap_key(current_key)
        candidate_text = decrypt_with_key(ciphertext, candidate_key)
        candidate_score = get_score(candidate_text)

        difference = candidate_score - current_score

        if difference > 0 or (
            temperature > 0
            and random.random() < math.exp(
                max(-700, difference / temperature)
            )
        ):
            current_key = candidate_key
            current_text = candidate_text
            current_score = candidate_score

        if current_score > best_score:
            best_key = current_key
            best_text = current_text
            best_score = current_score

        temperature *= cooling_rate

    # Deterministic 2-opt polish on the best SA key to fix last 1-2 swapped letters
    polished_key = hill_climb_2opt(ciphertext, best_key, max_rounds=5)
    polished_text = decrypt_with_key(ciphertext, polished_key)
    polished_score = get_score(polished_text)
    if polished_score >= best_score:
        best_key = polished_key
        best_text = polished_text
        best_score = polished_score

    details = score_candidate_details(best_text)

    return {
        "key": best_key,
        "plaintext": best_text,
        **details,
        "search_score": best_score,
        "used_overall_score": use_overall_score
    }


def _vectorized_2opt_latin(codes_arr, initial_perm, present_indices, max_rounds=12):
    """
    Vectorized NumPy SIMD 2-opt steepest ascent:
    evaluates ALL active letter-pair swaps in ONE single SIMD batch call (~2ms/round)!
    """
    perm = np.array(initial_perm, dtype=np.int32)
    best_score = float(score_latin_codes_batch(perm[codes_arr])[0])

    swap_pairs = []
    present_set = set(present_indices)
    for i in present_indices:
        for j in range(26):
            if j == i or (j in present_set and j < i):
                continue
            swap_pairs.append((i, j))

    if not swap_pairs:
        return perm, best_score

    num_swaps = len(swap_pairs)
    pair_i = np.array([p[0] for p in swap_pairs], dtype=np.int32)
    pair_j = np.array([p[1] for p in swap_pairs], dtype=np.int32)

    for _ in range(max_rounds):
        perms = np.broadcast_to(perm, (num_swaps, 26)).copy()
        rows = np.arange(num_swaps)
        perms[rows, pair_i], perms[rows, pair_j] = perms[rows, pair_j], perms[rows, pair_i]
        # Decode all candidate keys at once: shape (num_swaps, N)
        decoded = perms[:, codes_arr]
        scores = score_latin_codes_batch(decoded)
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) > best_score + 1e-6:
            best_score = float(scores[best_idx])
            perm = perms[best_idx].copy()
        else:
            break

    return perm, best_score


def _vectorized_3opt_latin(codes_arr, initial_perm, top_indices, max_rounds=4):
    """
    Vectorized NumPy SIMD 3-opt cycle polish (a -> b -> c -> a):
    escapes 2-opt local traps to push quadgram score as close to 0 as possible!
    """
    perm = np.array(initial_perm, dtype=np.int32)
    best_score = float(score_latin_codes_batch(perm[codes_arr])[0])
    idx_list = list(top_indices)[:14]
    if len(idx_list) < 3:
        return perm, best_score

    triples = []
    m = len(idx_list)
    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                ia, ib, ic = idx_list[a], idx_list[b], idx_list[c]
                triples.append((ia, ib, ic))
                triples.append((ia, ic, ib))

    num_t = len(triples)
    t0 = np.array([t[0] for t in triples], dtype=np.int32)
    t1 = np.array([t[1] for t in triples], dtype=np.int32)
    t2 = np.array([t[2] for t in triples], dtype=np.int32)
    rows = np.arange(num_t)

    for _ in range(max_rounds):
        perms = np.broadcast_to(perm, (num_t, 26)).copy()
        v0, v1, v2 = perms[rows, t0].copy(), perms[rows, t1].copy(), perms[rows, t2].copy()
        perms[rows, t0] = v1
        perms[rows, t1] = v2
        perms[rows, t2] = v0
        scores = score_latin_codes_batch(perms[:, codes_arr])
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) > best_score + 1e-6:
            best_score = float(scores[best_idx])
            perm = perms[best_idx].copy()
        else:
            break

    return perm, best_score


def _deep_batched_sa_latin(ciphertext, num_chains=64, steps=2200):
    """
    ONE BIG DEEP VECTORIZED RUN:
    Runs 64 simultaneous Simulated Annealing chains in NumPy SIMD (140,800 steps)
    with a multi-temperature ladder, followed by vectorized 2-opt + 3-opt polish!
    """
    clean = normalize_text(ciphertext)
    if len(clean) < 4:
        return []

    codes_arr = np.array([ord(c) - ord("A") for c in clean], dtype=np.int32)
    counts = Counter(codes_arr.tolist())
    present_indices = sorted(counts.keys())
    top_indices = [idx for idx, _ in counts.most_common(14)]
    if len(present_indices) < 2:
        return []

    rng = np.random.default_rng(3301)

    # Seed chain 0 with frequency alignment; chains 1..num_chains-1 with random permutations
    freq_hyp = frequency_hypothesis(ciphertext)
    freq_perm = np.array([ALPHABET.index(freq_hyp[c]) for c in ALPHABET], dtype=np.int32)
    perms = np.zeros((num_chains, 26), dtype=np.int32)
    perms[0] = freq_perm
    for c in range(1, num_chains):
        perms[c] = rng.permutation(26)

    curr_scores = score_latin_codes_batch(perms[:, codes_arr])
    best_perms = perms.copy()
    best_scores = curr_scores.copy()

    # Geometric temperature ladder across chains (cold exploiters + hot explorers)
    base_temps = np.geomspace(0.35, 3.5, num_chains).astype(np.float32)
    rows = np.arange(num_chains)
    present_arr = np.array(present_indices, dtype=np.int32)

    for step in range(steps):
        progress = step / max(1, steps - 1)
        # Smooth cooling + gentle mid-run reheat wave to escape deep local traps
        cool = (1.0 - 0.92 * progress)
        if 0.48 <= progress <= 0.54:
            cool *= 1.8
        temps = np.maximum(0.015, base_temps * cool)

        a = present_arr[rng.integers(0, len(present_arr), size=num_chains)]
        b = rng.integers(0, 26, size=num_chains)
        same = (a == b)
        b[same] = (b[same] + 1) % 26

        cand_perms = perms.copy()
        cand_perms[rows, a], cand_perms[rows, b] = cand_perms[rows, b], cand_perms[rows, a]
        cand_scores = score_latin_codes_batch(cand_perms[:, codes_arr])

        diff = cand_scores - curr_scores
        accept = (diff > 0) | (
            rng.random(num_chains) < np.exp(np.clip(diff / temps, -50.0, 0.0))
        )
        perms[accept] = cand_perms[accept]
        curr_scores[accept] = cand_scores[accept]

        improved_best = curr_scores > best_scores
        best_perms[improved_best] = perms[improved_best]
        best_scores[improved_best] = curr_scores[improved_best]

    # Polish the top 10 chains with Vectorized 2-Opt + 3-Opt + dictionary 2-opt!
    top_chain_idx = np.argsort(best_scores)[-10:][::-1]
    polished_keys = []
    seen = set()
    for ci in top_chain_idx:
        p2, _ = _vectorized_2opt_latin(codes_arr, best_perms[int(ci)], present_indices, max_rounds=12)
        p3, _ = _vectorized_3opt_latin(codes_arr, p2, top_indices, max_rounds=4)
        p4, _ = _vectorized_2opt_latin(codes_arr, p3, present_indices, max_rounds=6)
        key_str = "".join(ALPHABET[int(v)] for v in p4)
        # Final dictionary-aware 2-opt polish
        key_str = hill_climb_2opt(ciphertext, key_str, max_rounds=4)
        if key_str not in seen:
            seen.add(key_str)
            polished_keys.append(key_str)

    return polished_keys


def solve_short_text(
    ciphertext,
    restarts=40,
    iterations=6000,
    top_candidates=5,
    use_saved_results=True
):
    letters = normalize_text(ciphertext)

    if len(letters) < 4:
        raise ValueError(
            "Text must contain at least 4 English letters."
        )

    current_results = []

    # Stage 1: Fast Word-Pattern Constraint Satisfaction (CSP + 2-opt polish)
    csp_keys = solve_with_word_patterns(ciphertext, beam_width=55, max_words=24)
    for key in csp_keys:
        pt = decrypt_with_key(ciphertext, key)
        details = score_candidate_details(pt)
        current_results.append({
            "key": key,
            "plaintext": pt,
            **details,
            "search_score": details["score"],
            "used_overall_score": True,
        })

    # Stage 2: ONE BIG DEEP VECTORIZED 64-CHAIN SIMD SA + 2-OPT + 3-OPT RUN
    # (Replaces many slow small Python SA loops with 140,800+ SIMD evaluations!)
    csp_solved = any(
        r["dictionary_score"] >= 0.90 and r["quadgram_score"] > -4.50
        for r in current_results
    )
    chains = 16 if csp_solved else max(48, min(96, restarts * 2))
    steps = 800 if csp_solved else max(2200, min(4000, iterations // 2))

    deep_keys = _deep_batched_sa_latin(ciphertext, num_chains=chains, steps=steps)
    for key in deep_keys:
        pt = decrypt_with_key(ciphertext, key)
        details = score_candidate_details(pt)
        current_results.append({
            "key": key,
            "plaintext": pt,
            **details,
            "search_score": details["score"],
            "used_overall_score": True,
        })

    # Deduplicate by plaintext keeping highest score (closest to 0)
    best_by_pt = {}
    for item in current_results:
        pt = item["plaintext"]
        if pt not in best_by_pt or item["score"] > best_by_pt[pt]["score"]:
            best_by_pt[pt] = item

    best_results = sorted(
        best_by_pt.values(),
        key=lambda item: item["score"],
        reverse=True
    )[:top_candidates]

    return best_results


if __name__ == "__main__":
    test_text = (
        "THE CICADA RESEARCH ENGINE "
        "STUDIES UNKNOWN CIPHERS."
    )

    key = random_key()
    mapping = dict(zip(ALPHABET, key))
    ciphertext = "".join(mapping.get(char, char) for char in test_text)

    print("Original:  ", test_text)
    print("Ciphertext:", ciphertext)

    results = solve_short_text(ciphertext, restarts=15, iterations=4000, top_candidates=3)
    for index, result in enumerate(results, start=1):
        print(f"\n--- CANDIDATE {index} ---")
        print("Key:       ", result["key"])
        print("Score:     ", round(result["score"], 3))
        print("Quadgram:  ", round(result["quadgram_score"], 3))
        print("Dictionary:", round(result["dictionary_score"] * 100, 1), "%")
        print("Text:      ", result["plaintext"])
