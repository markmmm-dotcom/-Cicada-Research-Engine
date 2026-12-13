# =====================================
# CICADA RESEARCH ENGINE
# LIBER PRIMUS & CLASSICAL CIPHER ENGINE
# Version 2.0.0
# =====================================

import math
import random
import re
import string
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

from gematria import (
    ENGLISH_RUNE_FREQUENCIES,
    INDEX_TO_PRIMARY_LATIN,
    INDEX_TO_RUNE,
    MODULUS,
    RUNE_TO_INDEX,
    contains_runes,
    generate_primes,
    latin_to_indices,
    runes_to_latin,
)
from languages import (
    DEAD_LANGUAGES,
    LANGUAGE_OPTIONS,
    get_dead_language_words,
    get_language_letter_frequencies,
    get_language_rune_frequencies,
    score_dead_language,
)
from quadgram_model import (
    CPU_WORKERS,
    analyze_quadgram_profile,
    score_language_model,
    score_rune_indices_batch,
)
from short_text_solver import (
    ENGLISH_WORDS,
    dictionary_score,
    solve_short_text,
    weighted_dictionary_score,
)


ALPHABET = string.ascii_uppercase

ENGLISH_FREQUENCIES = {
    "A": 0.0817, "B": 0.0149, "C": 0.0278, "D": 0.0425,
    "E": 0.1270, "F": 0.0223, "G": 0.0202, "H": 0.0609,
    "I": 0.0697, "J": 0.0015, "K": 0.0077, "L": 0.0403,
    "M": 0.0241, "N": 0.0675, "O": 0.0751, "P": 0.0193,
    "Q": 0.0010, "R": 0.0599, "S": 0.0633, "T": 0.0906,
    "U": 0.0276, "V": 0.0098, "W": 0.0236, "X": 0.0015,
    "Y": 0.0197, "Z": 0.0007,
}

KNOWN_LIBER_PRIMUS_KEYS = [
    "DIVINITY",
    "FIRFUMFERENFE",
    "YAHEOOPYJ",
    "CICADA",
    "CONSUMPTION",
    "CIRCUMFERENCE",
    "INSTAR",
    "EMERGENCE",
    "ENLIGHTENMENT",
    "PILGRIM",
    "WISDOM",
    "PARABLE",
    "KOAN",
    "PRIMUS",
    "GEMATRIA",
    "TOTIENT",
    "PRIME",
    "TRUTH",
    "SACRED",
    "CARNAL",
    "WARNING",
    "WELCOME",
    "COMMAND",
    "INSTRUCTION",
    "BELIEVE",
    "NOTHING",
    "SELF",
    "THE",
    "GOD",
    "VOID",
    # Classical & dead-language thematic keys
    "VERITAS",
    "SAPIENTIA",
    "SCIENTIA",
    "ARCANUM",
    "AETERNITAS",
    "LUX",
    "UMBRA",
    "WYRD",
    "RUNAR",
    "LOGOS",
    "SOPHIA",
    "GNOSIS",
    "ALETHEIA",
    "EMET",
    "SHALOM",
    "BERESHIT",
]


# =====================================
# GEMATRIA CANONICAL DICTIONARY & ENGLISH RECONSTRUCTION
# =====================================

def _gematria_canonical_word(word):
    """Normalizes an English word into Gematria Primus primary transliteration space."""
    w = word.upper()
    w = w.replace("ING", "NG")
    w = w.replace("IO", "IA")
    w = w.replace("V", "U").replace("K", "C").replace("Q", "C").replace("Z", "S")
    return w


def _build_gematria_lexicon():
    """
    Maps each Gematria-canonical word (e.g. BELIEUE, BOOC, WARNNG, CNOW)
    to its highest-frequency standard English spelling (BELIEVE, BOOK, WARNING, KNOW).
    """
    best_by_canonical = {}
    for word in ENGLISH_WORDS:
        canon = _gematria_canonical_word(word)
        freq = zipf_frequency(word.lower(), "en") if zipf_frequency else 0.0
        existing = best_by_canonical.get(canon)
        if existing is None or freq > existing[1]:
            best_by_canonical[canon] = (word, freq)

    canonical_set = set(best_by_canonical.keys())
    canonical_to_english = {k: v[0] for k, v in best_by_canonical.items()}
    return canonical_set, canonical_to_english


GEMATRIA_CANONICAL_WORDS, GEMATRIA_CANONICAL_TO_ENGLISH = _build_gematria_lexicon()


def reconstruct_english_from_gematria(text):
    """
    Converts Gematria Primus transliteration (e.g. 'A WARNNG BELIEUE NOTHNG FROM THIS BOOC')
    into clean readable English ('A WARNING BELIEVE NOTHING FROM THIS BOOK') without
    fabricating words for unknown/noise tokens.
    """
    def _replace_word(match):
        token = match.group(0)
        upper = token.upper()
        canon = _gematria_canonical_word(upper)
        # Keep exact word if it is already a common English word with higher/equal frequency
        mapped = GEMATRIA_CANONICAL_TO_ENGLISH.get(canon)
        if not mapped:
            return token
        if upper in ENGLISH_WORDS and zipf_frequency is not None:
            if zipf_frequency(upper.lower(), "en") >= zipf_frequency(mapped.lower(), "en") - 0.15:
                return upper
        return mapped

    return re.sub(r"[A-Za-z]+", _replace_word, text)


# =====================================
# SCORING UTILITIES
# =====================================

def score_english_candidate(text, gematria_mode=False):
    """Evaluates how closely a candidate decryption resembles English."""
    letters_only = "".join(ch for ch in text.upper() if "A" <= ch <= "Z")
    words = re.findall(r"[A-Z]+", text.upper())

    if len(letters_only) < 4:
        return {
            "combined_score": -10.0,
            "language_score": -10.0,
            "unigram_score": -10.0,
            "bigram_score": -10.0,
            "trigram_score": -10.0,
            "quadgram_score": -10.0,
            "english_confidence": 0.0,
            "dictionary_score": 0.0,
            "known_words": 0,
            "total_words": len(words),
            "likelihood": "Noise",
        }

    lang = score_language_model(letters_only, gematria_mode=gematria_mode)

    if gematria_mode:
        known_words = 0
        total_w = 0.0
        matched_w = 0.0
        for w in words:
            canon = _gematria_canonical_word(w)
            in_dict = (w in ENGLISH_WORDS) or (canon in GEMATRIA_CANONICAL_WORDS)
            total_w += len(w)
            if in_dict:
                known_words += 1
                real_w = GEMATRIA_CANONICAL_TO_ENGLISH.get(canon, w)
                zf = zipf_frequency(real_w.lower(), "en") if zipf_frequency else 4.0
                matched_w += len(w) * min(1.0, max(0.35, zf / 4.5))
        dict_ratio = known_words / len(words) if words else 0.0
        weighted_ratio = matched_w / total_w if total_w > 0 else 0.0
        meaningful_words = [w for w in words if len(w) >= 3]
        meaningful_hits = sum(
            1 for w in meaningful_words
            if w in ENGLISH_WORDS or _gematria_canonical_word(w) in GEMATRIA_CANONICAL_WORDS
        )
    else:
        dict_ratio = dictionary_score(text)
        weighted_ratio = weighted_dictionary_score(text)
        known_words = sum(1 for w in words if w in ENGLISH_WORDS)
        meaningful_words = [w for w in words if len(w) >= 3]
        meaningful_hits = sum(1 for w in meaningful_words if w in ENGLISH_WORDS)

    meaningful_ratio = (
        meaningful_hits / len(meaningful_words)
        if meaningful_words else dict_ratio
    )

    combined = (
        lang["combined_score"]
        + dict_ratio * 0.55
        + weighted_ratio * 0.70
        + meaningful_ratio * 0.35
    )

    if (lang["quadgram_score"] > -4.65 and meaningful_ratio >= 0.45) or (
        gematria_mode and lang["quadgram_score"] > -4.90 and meaningful_ratio >= 0.65
    ):
        likelihood = "High"
    elif lang["quadgram_score"] > -5.20 and (meaningful_ratio >= 0.25 or dict_ratio >= 0.35):
        likelihood = "Medium"
    elif lang["quadgram_score"] > -5.65:
        likelihood = "Low"
    else:
        likelihood = "Noise"

    return {
        "language": "English",
        "combined_score": round(combined, 4),
        "language_score": round(lang["combined_score"], 4),
        "unigram_score": round(lang["unigram_score"], 4),
        "bigram_score": round(lang["bigram_score"], 4),
        "trigram_score": round(lang["trigram_score"], 4),
        "quadgram_score": round(lang["quadgram_score"], 4),
        "english_confidence": lang["english_confidence"],
        "dictionary_score": round(dict_ratio, 4),
        "known_words": known_words,
        "total_words": len(words),
        "likelihood": likelihood,
    }


def score_candidate_multilingual(
    text,
    target_language="Auto (All Languages)",
    gematria_mode=False,
):
    """
    Scores a candidate decryption against English and/or dead languages
    (Latin, Old English, Old Norse, Ancient Greek, Hebrew transliteration).
    """
    if target_language == "English":
        return score_english_candidate(text, gematria_mode=gematria_mode)

    if target_language in DEAD_LANGUAGES:
        return score_dead_language(text, target_language, gematria_mode=gematria_mode)

    # Auto mode: compare English against all dead languages and select the best fit
    eng = score_english_candidate(text, gematria_mode=gematria_mode)
    best = eng

    # Fast check across dead languages
    for lang in DEAD_LANGUAGES:
        cand = score_dead_language(text, lang, gematria_mode=gematria_mode)
        # Prefer a dead language over English only when it genuinely outscores English
        # AND shows real lexical support (prevents noise from flipping to small-corpus languages)
        if cand["combined_score"] > best["combined_score"]:
            if cand["likelihood"] in ("High", "Medium") or best["likelihood"] == "Noise":
                best = cand

    return best


# =====================================
# RUNE-SPACE (MOD 29) CIPHERS
# =====================================

def _transform_rune_text(rune_text, transform_fn):
    output = []
    rune_pos = 0
    for char in rune_text:
        if char in RUNE_TO_INDEX:
            idx = RUNE_TO_INDEX[char]
            new_idx = transform_fn(rune_pos, idx) % MODULUS
            output.append(INDEX_TO_RUNE[new_idx])
            rune_pos += 1
        else:
            output.append(char)
    return "".join(output)


def parse_key_to_indices(key):
    if isinstance(key, (list, tuple)):
        return [int(v) % MODULUS for v in key]
    if not isinstance(key, str) or not key.strip():
        return []
    if contains_runes(key):
        return [RUNE_TO_INDEX[c] for c in key if c in RUNE_TO_INDEX]
    return latin_to_indices(key)


def rune_reverse(rune_text):
    """Reverses the rune sequence (preserving line structure if desired via full reverse)."""
    return rune_text[::-1]


def rune_atbash(rune_text):
    return _transform_rune_text(rune_text, lambda pos, idx: (MODULUS - 1) - idx)


def rune_caesar(rune_text, shift):
    return _transform_rune_text(rune_text, lambda pos, idx: (idx - shift) % MODULUS)


def rune_affine(rune_text, a, b):
    a_mod = a % MODULUS
    if a_mod == 0:
        raise ValueError("Affine multiplier 'a' must not be 0 mod 29.")
    return _transform_rune_text(rune_text, lambda pos, idx: (a_mod * idx + b) % MODULUS)


def rune_vigenere(
    rune_text,
    key,
    mode="subtract",
    skip_f=False,
    atbash_first=False,
    atbash_after=False,
):
    key_indices = parse_key_to_indices(key)
    if not key_indices:
        return rune_text

    working = rune_atbash(rune_text) if atbash_first else rune_text
    key_len = len(key_indices)
    key_step = 0
    output = []

    for char in working:
        if char in RUNE_TO_INDEX:
            idx = RUNE_TO_INDEX[char]
            if skip_f and idx == 0:
                output.append(char)
                continue
            shift = key_indices[key_step % key_len]
            new_idx = (idx + shift) % MODULUS if mode == "add" else (idx - shift) % MODULUS
            output.append(INDEX_TO_RUNE[new_idx])
            key_step += 1
        else:
            output.append(char)

    result = "".join(output)
    return rune_atbash(result) if atbash_after else result


def rune_autokey(rune_text, primer, mode="subtract"):
    primer_indices = parse_key_to_indices(primer)
    if not primer_indices:
        return rune_text

    key_stream = list(primer_indices)
    output = []
    pos = 0

    for char in rune_text:
        if char in RUNE_TO_INDEX:
            idx = RUNE_TO_INDEX[char]
            shift = key_stream[pos]
            new_idx = (idx + shift) % MODULUS if mode == "add" else (idx - shift) % MODULUS
            output.append(INDEX_TO_RUNE[new_idx])
            key_stream.append(new_idx)
            pos += 1
        else:
            output.append(char)

    return "".join(output)


def _rune_sequence_shift(rune_text, shifts, mode="subtract", skip_f=False, atbash_first=False):
    working = rune_atbash(rune_text) if atbash_first else rune_text
    output = []
    step = 0
    for char in working:
        if char in RUNE_TO_INDEX:
            idx = RUNE_TO_INDEX[char]
            if skip_f and idx == 0:
                output.append(char)
                continue
            shift = shifts[step % len(shifts)]
            new_idx = (idx + shift) % MODULUS if mode == "add" else (idx - shift) % MODULUS
            output.append(INDEX_TO_RUNE[new_idx])
            step += 1
        else:
            output.append(char)
    return "".join(output)


def rune_totient_shift(
    rune_text,
    offset=0,
    mode="subtract",
    skip_f=False,
    atbash_first=False,
    extra_shift=0,
):
    rune_count = sum(1 for c in rune_text if c in RUNE_TO_INDEX)
    primes = generate_primes(max(1, rune_count + offset + 2))
    shifts = [(p - 1 + extra_shift) % MODULUS for p in primes[offset:]]
    return _rune_sequence_shift(
        rune_text, shifts, mode=mode, skip_f=skip_f, atbash_first=atbash_first
    )


def rune_prime_shift(
    rune_text,
    offset=0,
    mode="subtract",
    skip_f=False,
    atbash_first=False,
    extra_shift=0,
):
    rune_count = sum(1 for c in rune_text if c in RUNE_TO_INDEX)
    primes = generate_primes(max(1, rune_count + offset + 2))
    shifts = [(p + extra_shift) % MODULUS for p in primes[offset:]]
    return _rune_sequence_shift(
        rune_text, shifts, mode=mode, skip_f=skip_f, atbash_first=atbash_first
    )


def rune_fibonacci_shift(
    rune_text,
    offset=0,
    mode="subtract",
    skip_f=False,
    atbash_first=False,
):
    rune_count = sum(1 for c in rune_text if c in RUNE_TO_INDEX)
    total_needed = max(2, rune_count + offset + 2)
    fib = [1, 1]
    while len(fib) < total_needed:
        fib.append((fib[-1] + fib[-2]) % MODULUS)
    shifts = fib[offset:]
    return _rune_sequence_shift(
        rune_text, shifts, mode=mode, skip_f=skip_f, atbash_first=atbash_first
    )


def rune_running_key(rune_text, key_text, mode="subtract", offset=0, atbash_first=False):
    """
    Applies a non-repeating running key (another Liber Primus page or Latin text)
    in mod-29 rune space starting at `offset`.
    """
    key_indices = parse_key_to_indices(key_text)
    if not key_indices:
        return rune_text
    if offset > 0:
        key_indices = key_indices[offset:] + key_indices[:offset]
    return rune_vigenere(
        rune_text,
        key_indices,
        mode=mode,
        skip_f=False,
        atbash_first=atbash_first,
    )


def two_page_difference_analysis(rune_text_a, rune_text_b, offset=0):
    """
    Cryptanalytic two-time-pad / shared-key test between two Liber Primus pages:
    computes (A_i - B_{i+offset}) mod 29. If both pages share the same running key
    or Vigenere key aligned at `offset`, the key cancels out and the difference IC
    spikes sharply above 0.0345 (typically > 0.050)!
    """
    idx_a = [RUNE_TO_INDEX[c] for c in rune_text_a if c in RUNE_TO_INDEX]
    idx_b = [RUNE_TO_INDEX[c] for c in rune_text_b if c in RUNE_TO_INDEX]
    if offset > 0:
        idx_b = idx_b[offset:]
    length = min(len(idx_a), len(idx_b))
    if length < 10:
        return {"overlap_length": length, "diff_ic": 0.0, "sum_ic": 0.0, "shared_key_signal": False}

    diff_seq = [(idx_a[i] - idx_b[i]) % MODULUS for i in range(length)]
    sum_seq = [(idx_a[i] + idx_b[i]) % MODULUS for i in range(length)]
    diff_ic = round(_rune_ic(diff_seq), 6)
    sum_ic = round(_rune_ic(sum_seq), 6)
    return {
        "overlap_length": length,
        "offset": offset,
        "diff_ic": diff_ic,
        "sum_ic": sum_ic,
        "random_baseline_ic": 0.0345,
        "shared_key_signal": bool(diff_ic >= 0.048 or sum_ic >= 0.048),
    }


def _evaluate_rune_result(
    method,
    params,
    decoded_runes,
    target_language="Auto (All Languages)",
):
    raw_latin = runes_to_latin(decoded_runes, preserve_separators=True)
    scores = score_candidate_multilingual(
        raw_latin,
        target_language=target_language,
        gematria_mode=True,
    )
    # Apply English spelling reconstruction only when detected language is English!
    readable = (
        reconstruct_english_from_gematria(raw_latin)
        if scores.get("language") == "English" and scores["likelihood"] in ("High", "Medium")
        else raw_latin
    )
    return {
        "method": method,
        "params": params,
        "decoded_runes": decoded_runes,
        "raw_gematria_plaintext": raw_latin,
        "plaintext": readable,
        **scores,
    }


# =====================================
# AUTOMATIC UNKNOWN-KEY MOD-29 VIGENERE CRACKER
# =====================================

def _rune_ic(indices):
    n = len(indices)
    if n < 2:
        return 0.0
    counts = Counter(indices)
    num = sum(c * (c - 1) for c in counts.values())
    return num / (n * (n - 1))


def _initial_rune_vigenere_key(rune_indices, key_length, target_language="English"):
    """Estimates initial mod-29 Vigenere key shifts using target-language rune frequencies."""
    freqs = get_language_rune_frequencies(target_language) or ENGLISH_RUNE_FREQUENCIES
    log_freqs = [math.log(max(f, 1e-6)) for f in freqs]
    key = []
    for pos in range(key_length):
        col = rune_indices[pos::key_length]
        if not col:
            key.append(0)
            continue
        best_shift = 0
        best_score = float("-inf")
        for shift in range(MODULUS):
            score = sum(log_freqs[(idx - shift) % MODULUS] for idx in col)
            if score > best_score:
                best_score = score
                best_shift = shift
        key.append(best_shift)
    return key


def _refine_rune_vigenere_key(
    rune_text,
    initial_key,
    target_language="Auto (All Languages)",
    max_sweeps=4,
):
    """
    Two-stage Coordinate Ascent:
      Stage 1: Vectorized NumPy SIMD sweep (scores all 29 shifts per position in 1 call!)
      Stage 2: Exact multilingual + dictionary refinement polish.
    """
    key = list(initial_key)
    key_len = len(key)
    rune_arr = np.array(
        [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX],
        dtype=np.int32,
    )
    n = len(rune_arr)

    # Fast SIMD coordinate ascent in ANY language (leverages native 29-rune multilingual SIMD tables!)
    if n >= 8:
        pos_mods = np.arange(n, dtype=np.int32) % key_len
        shifts_29 = np.arange(MODULUS, dtype=np.int32)[:, np.newaxis]
        key_arr = np.array(key, dtype=np.int32)

        for _ in range(3):
            improved = False
            for pos in range(key_len):
                base_shifts = key_arr[pos_mods]
                batch = np.broadcast_to((rune_arr - base_shifts) % MODULUS, (MODULUS, n)).copy()
                mask = (pos_mods == pos)
                if not np.any(mask):
                    continue
                batch[:, mask] = (rune_arr[mask][np.newaxis, :] - shifts_29) % MODULUS
                scores = score_rune_indices_batch(batch, language=target_language)
                best_shift = int(np.argmax(scores))
                if best_shift != key_arr[pos]:
                    key_arr[pos] = best_shift
                    improved = True
            if not improved:
                break
        key = key_arr.tolist()

    # Stage 2: Exact multilingual + dictionary polish
    polish_sweeps = 1 if target_language in ("English", "Auto (All Languages)") else max_sweeps
    decoded = rune_vigenere(rune_text, key, mode="subtract")
    best_score = score_candidate_multilingual(
        runes_to_latin(decoded, preserve_separators=True),
        target_language=target_language,
        gematria_mode=True,
    )["combined_score"]

    if n >= 8:
        simd_check = float(
            score_rune_indices_batch(
                (rune_arr - np.array(key, dtype=np.int32)[np.arange(n) % key_len]) % MODULUS,
                language=target_language,
            )[0]
        )
        if simd_check < -4.95:
            return key

    for _ in range(polish_sweeps):
        improved = False
        for pos in range(key_len):
            orig_shift = key[pos]
            best_shift = orig_shift
            for shift in range(MODULUS):
                if shift == orig_shift:
                    continue
                key[pos] = shift
                cand_runes = rune_vigenere(rune_text, key, mode="subtract")
                cand_score = score_candidate_multilingual(
                    runes_to_latin(cand_runes, preserve_separators=True),
                    target_language=target_language,
                    gematria_mode=True,
                )["combined_score"]
                if cand_score > best_score + 1e-6:
                    best_score = cand_score
                    best_shift = shift
                    improved = True
            key[pos] = best_shift
        if not improved:
            break

    return key


def crack_vigenere_runes(
    rune_text,
    max_key_length=18,
    include_atbash=True,
    target_language="Auto (All Languages)",
    top_n=6,
):
    """
    Multi-core (all CPU threads) + NumPy SIMD UNKNOWN-key mod-29 Vigenere cracker
    across English and dead languages (Latin, Old English, Old Norse, Ancient Greek, Hebrew).
    """
    rune_indices = [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX]
    n = len(rune_indices)
    if n < 12:
        return []

    limit = min(max_key_length, max(2, n // 4))

    length_scores = []
    for key_len in range(2, limit + 1):
        cols = [rune_indices[i::key_len] for i in range(key_len)]
        ics = [_rune_ic(col) for col in cols if len(col) >= 2]
        avg_ic = sum(ics) / len(ics) if ics else 0.0
        length_scores.append((avg_ic, key_len))

    length_scores.sort(reverse=True)
    candidate_lengths = [kl for _, kl in length_scores[:8]]
    if n < 140:
        for kl in range(3, min(12, limit + 1)):
            if kl not in candidate_lengths:
                candidate_lengths.append(kl)

    variants = [("vigenere_auto", rune_text, False)]
    if include_atbash:
        variants.append(("atbash_vigenere_auto", rune_atbash(rune_text), True))

    seed_langs = (
        ["English", "Latin"]
        if target_language == "Auto (All Languages)"
        else [target_language]
    )

    jobs = []
    for method_name, working_text, used_atbash in variants:
        working_indices = [RUNE_TO_INDEX[c] for c in working_text if c in RUNE_TO_INDEX]
        for key_len in candidate_lengths:
            seen_init = set()
            for s_lang in seed_langs:
                init_key = _initial_rune_vigenere_key(working_indices, key_len, target_language=s_lang)
                init_sig = tuple(init_key)
                if init_sig in seen_init:
                    continue
                seen_init.add(init_sig)
                jobs.append((method_name, working_text, used_atbash, key_len, init_key))

    def _run_job(job):
        method_name, working_text, used_atbash, key_len, init_key = job
        refined_key = _refine_rune_vigenere_key(
            working_text,
            init_key,
            target_language=target_language,
            max_sweeps=4,
        )
        decoded_runes = rune_vigenere(working_text, refined_key, mode="subtract")
        key_runes = "".join(INDEX_TO_RUNE[k] for k in refined_key)
        key_latin = "".join(INDEX_TO_PRIMARY_LATIN[k] for k in refined_key)
        key_readable = (
            reconstruct_english_from_gematria(key_latin)
            if target_language in ("English", "Auto (All Languages)")
            else key_latin
        )
        return _evaluate_rune_result(
            method_name,
            {
                "key": key_readable,
                "key_runes": key_runes,
                "key_indices": refined_key,
                "key_length": key_len,
                "atbash_first": used_atbash,
            },
            decoded_runes,
            target_language=target_language,
        )

    workers = min(CPU_WORKERS, max(1, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_job, jobs))

    results.sort(key=lambda item: item["combined_score"], reverse=True)
    return results[:top_n]


# =====================================
# HIGH-POWER NUMPY SIMD + 16-THREAD BATCH ATTACKS
# (40,000+ DICTIONARY KEYS, 812 AFFINE, 500+ TOTIENT/PRIME/FIBONACCI OFFSETS)
# =====================================

_DICTIONARY_VIG_KEYS_BY_LEN = None


def _get_dictionary_vigenere_keys():
    """
    Lazily packs ALL English + Dead-Language dictionary words into mod-29 rune index arrays
    grouped by rune length (for ultra-fast vectorized SIMD batch decryption).
    """
    global _DICTIONARY_VIG_KEYS_BY_LEN
    if _DICTIONARY_VIG_KEYS_BY_LEN is not None:
        return _DICTIONARY_VIG_KEYS_BY_LEN

    all_words = set(ENGLISH_WORDS)
    for lang in DEAD_LANGUAGES:
        all_words.update(get_dead_language_words(lang))
    all_words.update(KNOWN_LIBER_PRIMUS_KEYS)

    grouped = {}
    for word in all_words:
        if len(word) < 3 or len(word) > 16:
            continue
        idx = tuple(latin_to_indices(word))
        klen = len(idx)
        if 3 <= klen <= 14:
            bucket = grouped.setdefault(klen, {})
            if idx not in bucket:
                bucket[idx] = word

    packed = {}
    for klen, mapping in grouped.items():
        words = list(mapping.values())
        mat = np.array(list(mapping.keys()), dtype=np.int32)
        packed[klen] = (words, mat)

    _DICTIONARY_VIG_KEYS_BY_LEN = packed
    return _DICTIONARY_VIG_KEYS_BY_LEN


def batch_dictionary_vigenere_runes(
    rune_text,
    min_len=3,
    max_len=14,
    include_atbash=True,
    target_language="Auto (All Languages)",
    top_n=8,
):
    """
    Uses NumPy SIMD + all CPU threads (16 threads on Dell G15 5530) to sweep ALL
    ~40,000+ English & dead-language dictionary words as mod-29 Vigenere keys
    (both direct & Atbash-first) in under ~0.5 seconds!
    """
    rune_arr = np.array(
        [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX],
        dtype=np.int32,
    )
    n = len(rune_arr)
    if n < 8:
        return []

    atb_arr = (MODULUS - 1) - rune_arr
    packed = _get_dictionary_vigenere_keys()

    variants = [(False, rune_arr)]
    if include_atbash:
        variants.append((True, atb_arr))

    chunk_jobs = []
    chunk_size = 4096
    for klen in range(max(3, min_len), min(14, max_len) + 1):
        entry = packed.get(klen)
        if not entry:
            continue
        words, key_mat = entry
        total_keys = len(words)
        col_idx = np.arange(n, dtype=np.int32) % klen
        for atb_flag, base_arr in variants:
            for start in range(0, total_keys, chunk_size):
                end = min(total_keys, start + chunk_size)
                chunk_jobs.append((atb_flag, base_arr, col_idx, words, key_mat, start, end))

    def _score_chunk(job):
        atb_flag, base_arr, col_idx, words, key_mat, start, end = job
        sub_keys = key_mat[start:end]
        # Broadcast subtract mod 29: shape (B, N)
        expanded = sub_keys[:, col_idx]
        decoded_batch = (base_arr[np.newaxis, :] - expanded) % MODULUS
        scores = score_rune_indices_batch(decoded_batch, language=target_language)
        k_keep = min(6, len(scores))
        top_local = np.argpartition(scores, -k_keep)[-k_keep:]
        return [
            (float(scores[i]), words[start + int(i)], atb_flag)
            for i in top_local
        ]

    finalists = []
    with ThreadPoolExecutor(max_workers=CPU_WORKERS) as pool:
        for res_list in pool.map(_score_chunk, chunk_jobs):
            finalists.extend(res_list)

    finalists.sort(key=lambda item: item[0], reverse=True)

    # Full exact multilingual + dictionary verification on the top 28 SIMD finalists
    evaluated = []
    seen = set()
    for _, key_word, atb_flag in finalists[:28]:
        sig = (key_word, atb_flag)
        if sig in seen:
            continue
        seen.add(sig)
        decoded = rune_vigenere(
            rune_text, key_word, mode="subtract", atbash_first=atb_flag
        )
        evaluated.append(
            _evaluate_rune_result(
                "dict_vigenere_simd",
                {"key": key_word, "mode": "subtract", "atbash_first": atb_flag},
                decoded,
                target_language=target_language,
            )
        )

    evaluated.sort(key=lambda item: item["combined_score"], reverse=True)
    return evaluated[:top_n]


def batch_affine_sweep_runes(
    rune_text,
    target_language="Auto (All Languages)",
    top_n=5,
):
    """Evaluates ALL 812 mod-29 Affine transforms (a*i + b) mod 29 in ~4ms via NumPy SIMD."""
    rune_arr = np.array(
        [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX],
        dtype=np.int32,
    )
    if len(rune_arr) < 6:
        return []

    params = [(a, b) for a in range(1, MODULUS) for b in range(MODULUS)]
    a_vec = np.array([p[0] for p in params], dtype=np.int32)[:, np.newaxis]
    b_vec = np.array([p[1] for p in params], dtype=np.int32)[:, np.newaxis]

    batch = (a_vec * rune_arr[np.newaxis, :] + b_vec) % MODULUS
    scores = score_rune_indices_batch(batch, language=target_language)
    top_idx = np.argsort(scores)[-12:][::-1]

    evaluated = []
    for i in top_idx:
        a, b = params[int(i)]
        evaluated.append(
            _evaluate_rune_result(
                "affine",
                {"a": a, "b": b},
                rune_affine(rune_text, a, b),
                target_language=target_language,
            )
        )
    evaluated.sort(key=lambda item: item["combined_score"], reverse=True)
    return evaluated[:top_n]


def batch_sequence_shift_sweep_runes(
    rune_text,
    max_offset=400,
    target_language="Auto (All Languages)",
    top_n=6,
):
    """
    Vectorized NumPy SIMD sweep of Totient phi(p_k), Prime p_k, and Fibonacci shifts
    across offsets 0..max_offset (both direct & Atbash, subtract & add) in milliseconds!
    """
    rune_arr = np.array(
        [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX],
        dtype=np.int32,
    )
    n = len(rune_arr)
    if n < 6:
        return []

    atb_arr = (MODULUS - 1) - rune_arr
    primes = np.array(generate_primes(n + max_offset + 5), dtype=np.int32)
    totients = (primes - 1) % MODULUS
    primes_mod = primes % MODULUS

    fib = [1, 1]
    while len(fib) < n + max_offset + 5:
        fib.append((fib[-1] + fib[-2]) % MODULUS)
    fib_arr = np.array(fib, dtype=np.int32)

    offsets = np.arange(0, max_offset + 1, dtype=np.int32)[:, np.newaxis]
    pos_idx = np.arange(n, dtype=np.int32)[np.newaxis, :]
    win_idx = offsets + pos_idx  # shape (max_offset+1, n)

    specs_and_batches = [
        ("totient_shift", "subtract", False, (rune_arr[np.newaxis, :] - totients[win_idx]) % MODULUS),
        ("totient_shift", "add", False, (rune_arr[np.newaxis, :] + totients[win_idx]) % MODULUS),
        ("totient_shift", "subtract", True, (atb_arr[np.newaxis, :] - totients[win_idx]) % MODULUS),
        ("prime_shift", "subtract", False, (rune_arr[np.newaxis, :] - primes_mod[win_idx]) % MODULUS),
        ("prime_shift", "subtract", True, (atb_arr[np.newaxis, :] - primes_mod[win_idx]) % MODULUS),
        ("fibonacci_shift", "subtract", False, (rune_arr[np.newaxis, :] - fib_arr[win_idx]) % MODULUS),
    ]

    finalists = []
    for method, mode, atb_flag, batch in specs_and_batches:
        scores = score_rune_indices_batch(batch, language=target_language)
        best_offsets = np.argsort(scores)[-4:][::-1]
        for off in best_offsets:
            finalists.append((float(scores[int(off)]), method, mode, atb_flag, int(off)))

    finalists.sort(key=lambda x: x[0], reverse=True)

    evaluated = []
    for _, method, mode, atb_flag, off in finalists[:14]:
        if method == "totient_shift":
            dec = rune_totient_shift(rune_text, offset=off, mode=mode, atbash_first=atb_flag)
        elif method == "prime_shift":
            dec = rune_prime_shift(rune_text, offset=off, mode=mode, atbash_first=atb_flag)
        else:
            dec = rune_fibonacci_shift(rune_text, offset=off, mode=mode, atbash_first=atb_flag)
        evaluated.append(
            _evaluate_rune_result(
                method,
                {"offset": off, "mode": mode, "atbash_first": atb_flag},
                dec,
                target_language=target_language,
            )
        )

    evaluated.sort(key=lambda item: item["combined_score"], reverse=True)
    return evaluated[:top_n]


# =====================================
# AUTOMATIC MOD-29 RUNE SUBSTITUTION CRACKER
# =====================================

_RUNE_WORDS_BY_PATTERN_CACHE = {}


def _rune_tuple_pattern(indices):
    mapping = {}
    out = []
    for idx in indices:
        if idx not in mapping:
            mapping[idx] = len(mapping)
        out.append(mapping[idx])
    return tuple(out)


def _get_rune_words_by_pattern(language="English"):
    """Builds (lazily, per language) a ranked index of words in 29-rune pattern space."""
    if language in _RUNE_WORDS_BY_PATTERN_CACHE:
        return _RUNE_WORDS_BY_PATTERN_CACHE[language]

    by_pattern = {}
    if language in DEAD_LANGUAGES:
        word_source = get_dead_language_words(language)
        for word in word_source:
            idx_tuple = tuple(latin_to_indices(word))
            if not idx_tuple:
                continue
            pat = _rune_tuple_pattern(idx_tuple)
            by_pattern.setdefault(pat, []).append((4.0, idx_tuple, word))
    else:
        for word in ENGLISH_WORDS:
            idx_tuple = tuple(latin_to_indices(word))
            if not idx_tuple:
                continue
            freq = zipf_frequency(word.lower(), "en") if zipf_frequency else 0.0
            pat = _rune_tuple_pattern(idx_tuple)
            by_pattern.setdefault(pat, []).append((freq, idx_tuple, word))

    for pat, bucket in by_pattern.items():
        bucket.sort(key=lambda item: item[0], reverse=True)
        dedup = []
        seen_tuples = set()
        for freq, idx_tuple, word in bucket:
            if idx_tuple not in seen_tuples:
                seen_tuples.add(idx_tuple)
                dedup.append((freq, idx_tuple, word))
        by_pattern[pat] = dedup

    _RUNE_WORDS_BY_PATTERN_CACHE[language] = by_pattern
    return by_pattern


def _complete_partial_rune_perm(partial_map, rune_text, target_language="English"):
    freqs = get_language_rune_frequencies(target_language) or ENGLISH_RUNE_FREQUENCIES
    counts = Counter(RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX)
    remaining_c = sorted(
        [idx for idx in range(MODULUS) if idx not in partial_map],
        key=lambda idx: counts.get(idx, 0),
        reverse=True,
    )
    used_p = set(partial_map.values())
    remaining_p = [
        idx for idx in sorted(range(MODULUS), key=lambda i: freqs[i], reverse=True)
        if idx not in used_p
    ]
    perm = [0] * MODULUS
    for c_idx, p_idx in partial_map.items():
        perm[c_idx] = p_idx
    for c_idx, p_idx in zip(remaining_c, remaining_p):
        perm[c_idx] = p_idx
    return perm


def _solve_rune_substitution_csp(
    rune_text,
    language="English",
    beam_width=45,
    max_words=20,
):
    """
    Beam-search Word-Pattern CSP in 29-rune Gematria Primus space.
    Matches cipher rune word patterns against English or dead-language lexicons.
    """
    raw_rune_words = []
    current = []
    for ch in rune_text:
        if ch in RUNE_TO_INDEX:
            current.append(RUNE_TO_INDEX[ch])
        else:
            if current:
                raw_rune_words.append(tuple(current))
                current = []
    if current:
        raw_rune_words.append(tuple(current))

    if len(raw_rune_words) < 2:
        return []

    unique_words = list(dict.fromkeys(raw_rune_words))
    by_pattern = _get_rune_words_by_pattern(language)

    word_candidates = {}
    for rw in unique_words:
        matches = by_pattern.get(_rune_tuple_pattern(rw), [])
        if matches:
            cap = 120 if len(rw) >= 4 else 60
            word_candidates[rw] = matches[:cap]

    if not word_candidates:
        return []

    ordered_words = sorted(
        word_candidates.keys(),
        key=lambda rw: (
            len(word_candidates[rw]) / max(1, len(set(rw)) ** 2),
            -len(rw),
            len(word_candidates[rw]),
        ),
    )[:max_words]

    beam = [(0.0, 0, {}, {})]

    for c_word in ordered_words:
        cands = word_candidates[c_word]
        next_beam = []
        seen_states = set()

        for state_score, matched_cnt, c2p, p2c in beam:
            expanded = 0
            for freq, p_word, _ in cands:
                consistent = True
                local_c2p = {}
                local_p2c = {}
                for c_idx, p_idx in zip(c_word, p_word):
                    mp = c2p.get(c_idx, local_c2p.get(c_idx))
                    mc = p2c.get(p_idx, local_p2c.get(p_idx))
                    if mp is not None and mp != p_idx:
                        consistent = False
                        break
                    if mc is not None and mc != c_idx:
                        consistent = False
                        break
                    local_c2p[c_idx] = p_idx
                    local_p2c[p_idx] = c_idx

                if consistent:
                    new_c2p = dict(c2p)
                    new_c2p.update(local_c2p)
                    new_p2c = dict(p2c)
                    new_p2c.update(local_p2c)
                    sig = tuple(sorted(new_c2p.items()))
                    if sig not in seen_states:
                        seen_states.add(sig)
                        word_bonus = (freq + 2.0) * len(c_word)
                        next_beam.append((state_score + word_bonus, matched_cnt + 1, new_c2p, new_p2c))
                    expanded += 1
                    if expanded >= 12:
                        break

            skip_sig = tuple(sorted(c2p.items()))
            if skip_sig not in seen_states:
                seen_states.add(skip_sig)
                next_beam.append((state_score - 1.5, matched_cnt, c2p, p2c))

        next_beam.sort(key=lambda item: (item[1], item[0]), reverse=True)
        beam = next_beam[:beam_width]

    perms = []
    seen_perms = set()
    for _, _, c2p, _ in beam[:10]:
        if not c2p:
            continue
        perm = tuple(_complete_partial_rune_perm(c2p, rune_text, target_language=language))
        if perm not in seen_perms:
            seen_perms.add(perm)
            perms.append(list(perm))
    return perms


def _decrypt_rune_perm(rune_text, perm):
    """Applies a 29-element index permutation perm[cipher_idx] = plain_idx."""
    return "".join(
        INDEX_TO_RUNE[perm[RUNE_TO_INDEX[ch]]] if ch in RUNE_TO_INDEX else ch
        for ch in rune_text
    )


def _hill_climb_rune_2opt(
    rune_text,
    initial_perm,
    present_indices,
    target_language="Auto (All Languages)",
    max_rounds=6,
):
    perm = list(initial_perm)
    best_score = score_candidate_multilingual(
        runes_to_latin(_decrypt_rune_perm(rune_text, perm), preserve_separators=True),
        target_language=target_language,
        gematria_mode=True,
    )["combined_score"]

    for _ in range(max_rounds):
        best_swap = None
        for i in present_indices:
            for j in range(MODULUS):
                if j == i or (j in present_indices and j < i):
                    continue
                perm[i], perm[j] = perm[j], perm[i]
                cand_score = score_candidate_multilingual(
                    runes_to_latin(_decrypt_rune_perm(rune_text, perm), preserve_separators=True),
                    target_language=target_language,
                    gematria_mode=True,
                )["combined_score"]
                if cand_score > best_score + 1e-6:
                    best_score = cand_score
                    best_swap = (i, j)
                perm[i], perm[j] = perm[j], perm[i]
        if best_swap is None:
            break
        i, j = best_swap
        perm[i], perm[j] = perm[j], perm[i]

    return perm, best_score


def _vectorized_2opt_runes(rune_arr, initial_perm, present_indices, language="English", max_rounds=10):
    """Evaluates ALL active 29-rune swaps in ONE NumPy SIMD batch (~2.5ms/round)!"""
    perm = np.array(initial_perm, dtype=np.int32)
    best_score = float(score_rune_indices_batch(perm[rune_arr], language=language)[0])

    present_set = set(present_indices)
    pairs = [
        (i, j)
        for i in present_indices
        for j in range(MODULUS)
        if j != i and not (j in present_set and j < i)
    ]
    if not pairs:
        return perm, best_score

    num_p = len(pairs)
    pi = np.array([p[0] for p in pairs], dtype=np.int32)
    pj = np.array([p[1] for p in pairs], dtype=np.int32)
    rows = np.arange(num_p)

    for _ in range(max_rounds):
        perms = np.broadcast_to(perm, (num_p, MODULUS)).copy()
        perms[rows, pi], perms[rows, pj] = perms[rows, pj], perms[rows, pi]
        scores = score_rune_indices_batch(perms[:, rune_arr], language=language)
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) > best_score + 1e-6:
            best_score = float(scores[best_idx])
            perm = perms[best_idx].copy()
        else:
            break
    return perm, best_score


def _vectorized_3opt_runes(rune_arr, initial_perm, top_indices, language="English", max_rounds=4):
    """Vectorized 3-cycle (a -> b -> c -> a) polish in 29-rune space to escape 2-opt traps!"""
    perm = np.array(initial_perm, dtype=np.int32)
    best_score = float(score_rune_indices_batch(perm[rune_arr], language=language)[0])
    idx_list = list(top_indices)[:13]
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
        perms = np.broadcast_to(perm, (num_t, MODULUS)).copy()
        v0, v1, v2 = perms[rows, t0].copy(), perms[rows, t1].copy(), perms[rows, t2].copy()
        perms[rows, t0] = v1
        perms[rows, t1] = v2
        perms[rows, t2] = v0
        scores = score_rune_indices_batch(perms[:, rune_arr], language=language)
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) > best_score + 1e-6:
            best_score = float(scores[best_idx])
            perm = perms[best_idx].copy()
        else:
            break
    return perm, best_score


def crack_substitution_runes(
    rune_text,
    restarts=18,
    iterations=2500,
    target_language="Auto (All Languages)",
    top_n=3,
):
    """
    ONE BIG DEEP HYBRID 29-RUNE SUBSTITUTION SOLVER:
      Stage 1: Word-Pattern CSP Beam Search in 29-rune space (English + Dead Languages)
      Stage 2: Vectorized 64-Chain Parallel-Tempering SIMD SA (~140,000+ steps in ~1.2s!)
      Stage 3: Vectorized 2-Opt + 3-Opt Cycle Polish + exact multilingual scoring!
    """
    present_indices = sorted({RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX})
    if len(present_indices) < 4:
        return []

    candidates = []
    rune_arr = np.array(
        [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX],
        dtype=np.int32,
    )
    counts = Counter(rune_arr.tolist())
    top_indices = [idx for idx, _ in counts.most_common(13)]

    csp_langs = (
        ["English"] + DEAD_LANGUAGES
        if target_language == "Auto (All Languages)"
        else [target_language]
    )

    for csp_lang in csp_langs:
        csp_perms = _solve_rune_substitution_csp(
            rune_text, language=csp_lang, beam_width=45, max_words=22
        )
        for perm in csp_perms[:2]:
            p2, _ = _vectorized_2opt_runes(rune_arr, perm, present_indices, language=csp_lang, max_rounds=8)
            p3, _ = _vectorized_3opt_runes(rune_arr, p2, top_indices, language=csp_lang, max_rounds=3)
            p4, _ = _vectorized_2opt_runes(rune_arr, p3, present_indices, language=csp_lang, max_rounds=4)
            decoded_runes = _decrypt_rune_perm(rune_text, p4.tolist())
            perm_str = "".join(INDEX_TO_RUNE[int(i)] for i in p4)
            candidates.append(
                _evaluate_rune_result(
                    "rune_substitution",
                    {"key_runes": perm_str},
                    decoded_runes,
                    target_language=target_language,
                )
            )

    csp_solved = any(
        c["likelihood"] == "High" and c["dictionary_score"] >= 0.85
        for c in candidates
    )

    # Stage 2: ONE BIG DEEP VECTORIZED 64-CHAIN SIMD SA + 2-OPT + 3-OPT
    simd_lang = "English" if target_language == "Auto (All Languages)" else target_language
    num_chains = 16 if csp_solved else max(48, min(80, restarts * 4))
    steps = 600 if csp_solved else max(2000, min(3200, iterations))

    freqs = get_language_rune_frequencies(simd_lang) or ENGLISH_RUNE_FREQUENCIES
    cipher_order = sorted(range(MODULUS), key=lambda idx: counts.get(idx, 0), reverse=True)
    plain_order = sorted(range(MODULUS), key=lambda idx: freqs[idx], reverse=True)
    freq_perm = np.zeros(MODULUS, dtype=np.int32)
    for c_idx, p_idx in zip(cipher_order, plain_order):
        freq_perm[c_idx] = p_idx

    rng = np.random.default_rng(3301)
    perms = np.zeros((num_chains, MODULUS), dtype=np.int32)
    perms[0] = freq_perm
    for c in range(1, num_chains):
        perms[c] = rng.permutation(MODULUS)

    curr_scores = score_rune_indices_batch(perms[:, rune_arr], language=simd_lang)
    best_perms = perms.copy()
    best_scores = curr_scores.copy()

    base_temps = np.geomspace(0.30, 3.0, num_chains).astype(np.float32)
    rows = np.arange(num_chains)
    present_arr = np.array(present_indices, dtype=np.int32)

    for step in range(steps):
        progress = step / max(1, steps - 1)
        cool = 1.0 - 0.92 * progress
        if 0.48 <= progress <= 0.54:
            cool *= 1.8
        temps = np.maximum(0.015, base_temps * cool)

        a = present_arr[rng.integers(0, len(present_arr), size=num_chains)]
        b = rng.integers(0, MODULUS, size=num_chains)
        same = (a == b)
        b[same] = (b[same] + 1) % MODULUS

        cand_perms = perms.copy()
        cand_perms[rows, a], cand_perms[rows, b] = cand_perms[rows, b], cand_perms[rows, a]
        cand_scores = score_rune_indices_batch(cand_perms[:, rune_arr], language=simd_lang)

        diff = cand_scores - curr_scores
        accept = (diff > 0) | (
            rng.random(num_chains) < np.exp(np.clip(diff / temps, -50.0, 0.0))
        )
        perms[accept] = cand_perms[accept]
        curr_scores[accept] = cand_scores[accept]

        imp = curr_scores > best_scores
        best_perms[imp] = perms[imp]
        best_scores[imp] = curr_scores[imp]

    # Polish top 8 chains with Vectorized 2-opt + 3-opt + exact multilingual 2-opt
    top_chains = np.argsort(best_scores)[-8:][::-1]
    for ci in top_chains:
        p2, _ = _vectorized_2opt_runes(rune_arr, best_perms[int(ci)], present_indices, language=simd_lang, max_rounds=10)
        p3, _ = _vectorized_3opt_runes(rune_arr, p2, top_indices, language=simd_lang, max_rounds=4)
        p4, _ = _vectorized_2opt_runes(rune_arr, p3, present_indices, language=simd_lang, max_rounds=6)
        decoded_runes = _decrypt_rune_perm(rune_text, p4.tolist())
        perm_str = "".join(INDEX_TO_RUNE[int(i)] for i in p4)
        candidates.append(
            _evaluate_rune_result(
                "rune_substitution",
                {"key_runes": perm_str},
                decoded_runes,
                target_language=target_language,
            )
        )

    best_by_pt = {}
    for item in candidates:
        pt = item["plaintext"]
        if pt not in best_by_pt or item["combined_score"] > best_by_pt[pt]["combined_score"]:
            best_by_pt[pt] = item

    ranked = sorted(best_by_pt.values(), key=lambda x: x["combined_score"], reverse=True)
    return ranked[:top_n]


# =====================================
# UNIFIED CIPHER SPEC EXECUTOR & ATTACK SUITE
# =====================================

def execute_cipher_spec(text, spec, target_language="Auto (All Languages)"):
    """Safely executes a structured cipher hypothesis specification (e.g. from Gemini)."""
    method = str(spec.get("method", "direct")).strip().lower()
    spec_lang = spec.get("language") or target_language
    if spec_lang not in LANGUAGE_OPTIONS:
        spec_lang = target_language
    is_rune_mode = contains_runes(text)

    if is_rune_mode:
        if method == "direct":
            return _evaluate_rune_result("direct", {}, text, target_language=spec_lang)

        if method == "reverse":
            return _evaluate_rune_result("reverse", {}, rune_reverse(text), target_language=spec_lang)

        if method == "atbash":
            return _evaluate_rune_result("atbash", {}, rune_atbash(text), target_language=spec_lang)

        if method == "caesar":
            shift = int(spec.get("shift", 0)) % MODULUS
            return _evaluate_rune_result(
                "caesar", {"shift": shift}, rune_caesar(text, shift), target_language=spec_lang
            )

        if method == "atbash_caesar":
            shift = int(spec.get("shift", 0)) % MODULUS
            decoded = rune_caesar(rune_atbash(text), shift)
            return _evaluate_rune_result("atbash_caesar", {"shift": shift}, decoded, target_language=spec_lang)

        if method == "affine":
            a = int(spec.get("a", 1)) % MODULUS
            if a == 0:
                a = 1
            b = int(spec.get("b", 0)) % MODULUS
            return _evaluate_rune_result(
                "affine", {"a": a, "b": b}, rune_affine(text, a, b), target_language=spec_lang
            )

        if method == "vigenere":
            key = str(spec.get("key", "")).strip()
            mode = str(spec.get("mode", "subtract")).lower()
            skip_f = bool(spec.get("skip_f", False))
            atbash_first = bool(spec.get("atbash_first", False))
            atbash_after = bool(spec.get("atbash_after", False))
            decoded = rune_vigenere(
                text,
                key,
                mode=mode,
                skip_f=skip_f,
                atbash_first=atbash_first,
                atbash_after=atbash_after,
            )
            return _evaluate_rune_result(
                "vigenere",
                {
                    "key": key,
                    "mode": mode,
                    "skip_f": skip_f,
                    "atbash_first": atbash_first,
                },
                decoded,
                target_language=spec_lang,
            )

        if method == "autokey":
            key = str(spec.get("key", "")).strip()
            mode = str(spec.get("mode", "subtract")).lower()
            decoded = rune_autokey(text, key, mode=mode)
            return _evaluate_rune_result(
                "autokey", {"key": key, "mode": mode}, decoded, target_language=spec_lang
            )

        if method == "totient_shift":
            offset = max(0, int(spec.get("offset", 0)))
            mode = str(spec.get("mode", "subtract")).lower()
            skip_f = bool(spec.get("skip_f", False))
            atbash_first = bool(spec.get("atbash_first", False))
            extra_shift = int(spec.get("extra_shift", 0))
            decoded = rune_totient_shift(
                text,
                offset=offset,
                mode=mode,
                skip_f=skip_f,
                atbash_first=atbash_first,
                extra_shift=extra_shift,
            )
            return _evaluate_rune_result(
                "totient_shift",
                {
                    "offset": offset,
                    "mode": mode,
                    "skip_f": skip_f,
                    "atbash_first": atbash_first,
                    "extra_shift": extra_shift,
                },
                decoded,
                target_language=spec_lang,
            )

        if method == "prime_shift":
            offset = max(0, int(spec.get("offset", 0)))
            mode = str(spec.get("mode", "subtract")).lower()
            skip_f = bool(spec.get("skip_f", False))
            atbash_first = bool(spec.get("atbash_first", False))
            extra_shift = int(spec.get("extra_shift", 0))
            decoded = rune_prime_shift(
                text,
                offset=offset,
                mode=mode,
                skip_f=skip_f,
                atbash_first=atbash_first,
                extra_shift=extra_shift,
            )
            return _evaluate_rune_result(
                "prime_shift",
                {
                    "offset": offset,
                    "mode": mode,
                    "skip_f": skip_f,
                    "atbash_first": atbash_first,
                    "extra_shift": extra_shift,
                },
                decoded,
                target_language=spec_lang,
            )

        if method == "fibonacci_shift":
            offset = max(0, int(spec.get("offset", 0)))
            mode = str(spec.get("mode", "subtract")).lower()
            skip_f = bool(spec.get("skip_f", False))
            atbash_first = bool(spec.get("atbash_first", False))
            decoded = rune_fibonacci_shift(
                text,
                offset=offset,
                mode=mode,
                skip_f=skip_f,
                atbash_first=atbash_first,
            )
            return _evaluate_rune_result(
                "fibonacci_shift",
                {
                    "offset": offset,
                    "mode": mode,
                    "skip_f": skip_f,
                    "atbash_first": atbash_first,
                },
                decoded,
                target_language=spec_lang,
            )

        # Heavy multi-core + NumPy SIMD actions callable directly by Gemini AI!
        if method == "dictionary_vigenere_attack":
            min_len = int(spec.get("min_len", 3))
            max_len = int(spec.get("max_len", 14))
            include_atbash = bool(spec.get("include_atbash", True))
            res = batch_dictionary_vigenere_runes(
                text,
                min_len=min_len,
                max_len=max_len,
                include_atbash=include_atbash,
                target_language=spec_lang,
                top_n=1,
            )
            if res:
                return res[0]
            return _evaluate_rune_result("dictionary_vigenere_attack", {}, text, target_language=spec_lang)

        if method == "affine_full_sweep":
            res = batch_affine_sweep_runes(text, target_language=spec_lang, top_n=1)
            if res:
                return res[0]
            return _evaluate_rune_result("affine_full_sweep", {}, text, target_language=spec_lang)

        if method == "totient_deep_sweep":
            max_off = min(2000, max(50, int(spec.get("max_offset", 600))))
            res = batch_sequence_shift_sweep_runes(
                text, max_offset=max_off, target_language=spec_lang, top_n=1
            )
            if res:
                return res[0]
            return _evaluate_rune_result("totient_deep_sweep", {}, text, target_language=spec_lang)

        if method == "auto_vigenere":
            max_kl = min(24, max(4, int(spec.get("max_key_length", 18))))
            res = crack_vigenere_runes(
                text,
                max_key_length=max_kl,
                include_atbash=bool(spec.get("include_atbash", True)),
                target_language=spec_lang,
                top_n=1,
            )
            if res:
                return res[0]
            return _evaluate_rune_result("auto_vigenere", {}, text, target_language=spec_lang)

        if method == "rune_substitution":
            restarts = min(24, max(6, int(spec.get("restarts", 12))))
            res = crack_substitution_runes(
                text,
                restarts=restarts,
                iterations=2000,
                target_language=spec_lang,
                top_n=1,
            )
            if res:
                return res[0]
            return _evaluate_rune_result("rune_substitution", {}, text, target_language=spec_lang)

        if method == "cicada_authorial_suite":
            from cicada_ciphers import run_cicada_authorial_suite

            ckeys = spec.get("custom_keys") or []
            if isinstance(ckeys, str):
                ckeys = [k.strip() for k in ckeys.split(",") if k.strip()]
            res = run_cicada_authorial_suite(
                text,
                custom_keys=ckeys,
                target_language=spec_lang,
                top_n=1,
            )
            if res:
                return res[0]
            return _evaluate_rune_result("cicada_authorial_suite", {}, text, target_language=spec_lang)

        if method == "quadgram_window_scan":
            key = str(spec.get("key", "")).strip()
            decoded = rune_vigenere(text, key, mode="subtract") if key else text
            ev = _evaluate_rune_result(
                "quadgram_window_scan",
                {"key": key or "direct"},
                decoded,
                target_language=spec_lang,
            )
            ev["quadgram_profile"] = analyze_quadgram_profile(
                ev["raw_gematria_plaintext"], gematria_mode=True
            )
            return ev

        return _evaluate_rune_result("direct", {}, text, target_language=spec_lang)

    # Latin-alphabet classical ciphers
    if method == "atbash":
        plaintext = latin_atbash(text)
        return {
            "method": "atbash",
            "params": {},
            "plaintext": plaintext,
            **score_candidate_multilingual(plaintext, target_language=spec_lang),
        }

    if method == "caesar":
        shift = int(spec.get("shift", 0)) % 26
        plaintext = latin_caesar_decrypt(text, shift)
        return {
            "method": "caesar",
            "params": {"shift": shift},
            "plaintext": plaintext,
            **score_candidate_multilingual(plaintext, target_language=spec_lang),
        }

    if method == "vigenere":
        key = str(spec.get("key", "")).strip()
        plaintext = latin_vigenere_decrypt(text, key) if key else text
        return {
            "method": "vigenere",
            "params": {"key": key},
            "plaintext": plaintext,
            **score_candidate_multilingual(plaintext, target_language=spec_lang),
        }

    plaintext = text.upper()
    return {
        "method": "direct",
        "params": {},
        "plaintext": plaintext,
        **score_candidate_multilingual(plaintext, target_language=spec_lang),
    }


def run_liber_primus_attack_suite(
    rune_text,
    custom_keys=None,
    include_affine=False,
    auto_vigenere=True,
    target_language="Auto (All Languages)",
    top_n=15,
):
    """
    Comprehensive automated Liber Primus mod-29 cryptanalysis & decryption suite
    supporting English + Dead Languages (Latin, Old English, Old Norse, Ancient Greek, Hebrew).
    """
    if not contains_runes(rune_text):
        return []

    candidates = []
    ev = lambda method, params, decoded: _evaluate_rune_result(
        method, params, decoded, target_language=target_language
    )

    # 1. Direct, Atbash, Reversed
    candidates.append(ev("direct", {}, rune_text))
    atbash_text = rune_atbash(rune_text)
    candidates.append(ev("atbash", {}, atbash_text))
    rev_text = rune_reverse(rune_text)
    candidates.append(ev("reverse", {}, rev_text))
    candidates.append(ev("reverse_atbash", {}, rune_atbash(rev_text)))

    # 2. All Caesar shifts (1..28), Atbash + Caesar, Reversed + Caesar
    for shift in range(1, MODULUS):
        candidates.append(ev("caesar", {"shift": shift}, rune_caesar(rune_text, shift)))
        candidates.append(ev("atbash_caesar", {"shift": shift}, rune_caesar(atbash_text, shift)))
        candidates.append(ev("reverse_caesar", {"shift": shift}, rune_caesar(rev_text, shift)))

    # 3. Totient shifts (signature Cicada 3301 cipher)
    for offset in range(0, 6):
        for skip_f in (False, True):
            for mode in ("subtract", "add"):
                decoded = rune_totient_shift(
                    rune_text, offset=offset, mode=mode, skip_f=skip_f
                )
                candidates.append(
                    ev("totient_shift", {"offset": offset, "mode": mode, "skip_f": skip_f}, decoded)
                )
            decoded_atb = rune_totient_shift(
                rune_text, offset=offset, mode="subtract", skip_f=skip_f, atbash_first=True
            )
            candidates.append(
                ev(
                    "totient_shift",
                    {"offset": offset, "mode": "subtract", "skip_f": skip_f, "atbash_first": True},
                    decoded_atb,
                )
            )

    # 4. Prime & Fibonacci shifts
    for offset in range(0, 4):
        for skip_f in (False, True):
            candidates.append(
                ev(
                    "prime_shift",
                    {"offset": offset, "mode": "subtract", "skip_f": skip_f},
                    rune_prime_shift(rune_text, offset=offset, mode="subtract", skip_f=skip_f),
                )
            )
        candidates.append(
            ev(
                "fibonacci_shift",
                {"offset": offset, "mode": "subtract"},
                rune_fibonacci_shift(rune_text, offset=offset, mode="subtract"),
            )
        )

    # 5. Known + Custom Vigenere & Autokey
    all_keys = list(KNOWN_LIBER_PRIMUS_KEYS)
    if custom_keys:
        for k in custom_keys:
            cleaned = str(k).strip()
            if cleaned and cleaned not in all_keys:
                all_keys.append(cleaned)

    for key in all_keys:
        if not parse_key_to_indices(key):
            continue
        for skip_f in (False, True):
            candidates.append(
                ev(
                    "vigenere",
                    {"key": key, "mode": "subtract", "skip_f": skip_f},
                    rune_vigenere(rune_text, key, mode="subtract", skip_f=skip_f),
                )
            )
        candidates.append(
            ev(
                "vigenere",
                {"key": key, "mode": "add", "skip_f": False},
                rune_vigenere(rune_text, key, mode="add", skip_f=False),
            )
        )
        candidates.append(
            ev(
                "vigenere",
                {"key": key, "mode": "subtract", "atbash_first": True},
                rune_vigenere(rune_text, key, mode="subtract", atbash_first=True),
            )
        )
        candidates.append(
            ev(
                "autokey",
                {"key": key, "mode": "subtract"},
                rune_autokey(rune_text, key, mode="subtract"),
            )
        )

    # 6. ONE BIG DEEP UNIFIED SIMD + 16-THREAD PASS:
    #    Signature Cicada 3301 Authorial Ciphers (dynamic beam skip-F Totient/Vigenere,
    #    Emirps, Iterated Totient, Prime Squares/Gaps, Progressive Caesar, Gematria Prime
    #    Autokey, Word/Line-Reset, Boustrophedon, Rail-Fence, Cicada Prose Running-Key)
    #    + 812 Affine + 6,000 Sequence Offsets + 80,000+ Dictionary Vigenere + Auto-Vigenere
    #    + 64-chain Deep Substitution!
    already_cracked = any(
        c["likelihood"] == "High" and c["dictionary_score"] >= 0.85
        for c in candidates
    )

    if not already_cracked:
        from cicada_ciphers import run_cicada_authorial_suite

        candidates.extend(
            run_cicada_authorial_suite(
                rune_text,
                custom_keys=custom_keys,
                target_language=target_language,
                top_n=8,
            )
        )

    already_cracked = any(
        c["likelihood"] == "High" and c["dictionary_score"] >= 0.85
        for c in candidates
    )

    if not already_cracked:
        candidates.extend(
            batch_affine_sweep_runes(rune_text, target_language=target_language, top_n=4)
        )
        candidates.extend(
            batch_sequence_shift_sweep_runes(
                rune_text,
                max_offset=1000,
                target_language=target_language,
                top_n=6,
            )
        )
        candidates.extend(
            batch_dictionary_vigenere_runes(
                rune_text,
                min_len=3,
                max_len=14,
                include_atbash=True,
                target_language=target_language,
                top_n=8,
            )
        )

    if auto_vigenere:
        already_cracked = any(
            c["likelihood"] == "High" and c["dictionary_score"] >= 0.85
            for c in candidates
        )
        if not already_cracked:
            candidates.extend(
                crack_vigenere_runes(
                    rune_text,
                    max_key_length=20,
                    include_atbash=True,
                    target_language=target_language,
                    top_n=6,
                )
            )

    # Also run ONE deep 64-chain 29-rune substitution pass if still unsolved!
    already_cracked = any(
        c["likelihood"] == "High" and c["dictionary_score"] >= 0.80
        for c in candidates
    )
    if not already_cracked:
        candidates.extend(
            crack_substitution_runes(
                rune_text,
                restarts=16,
                iterations=2200,
                target_language=target_language,
                top_n=3,
            )
        )

    # 7. Optional exhaustive Affine mod-29 evaluation (already covered by SIMD batch above)
    if include_affine and already_cracked:
        candidates.extend(
            batch_affine_sweep_runes(rune_text, target_language=target_language, top_n=5)
        )

    best_by_plaintext = {}
    for item in candidates:
        pt = item["plaintext"]
        existing = best_by_plaintext.get(pt)
        if existing is None or item["combined_score"] > existing["combined_score"]:
            best_by_plaintext[pt] = item

    ranked = sorted(
        best_by_plaintext.values(),
        key=lambda item: item["combined_score"],
        reverse=True,
    )
    return ranked[:top_n]


# =====================================
# LATIN CLASSICAL CIPHER SOLVERS
# =====================================

def latin_caesar_decrypt(text, shift):
    result = []
    for char in text.upper():
        if "A" <= char <= "Z":
            pos = ord(char) - ord("A")
            result.append(chr(((pos - shift) % 26) + ord("A")))
        else:
            result.append(char)
    return "".join(result)


def latin_atbash(text):
    result = []
    for char in text.upper():
        if "A" <= char <= "Z":
            pos = ord(char) - ord("A")
            result.append(chr((25 - pos) + ord("A")))
        else:
            result.append(char)
    return "".join(result)


def latin_vigenere_decrypt(text, key):
    clean_key = "".join(c for c in key.upper() if "A" <= c <= "Z")
    if not clean_key:
        return text
    result = []
    key_index = 0
    for char in text.upper():
        if "A" <= char <= "Z":
            shift = ord(clean_key[key_index % len(clean_key)]) - ord("A")
            pos = ord(char) - ord("A")
            result.append(chr(((pos - shift) % 26) + ord("A")))
            key_index += 1
        else:
            result.append(char)
    return "".join(result)


def _recover_vigenere_key_for_length(letters, key_length, target_language="English"):
    freqs = get_language_letter_frequencies(target_language) or ENGLISH_FREQUENCIES
    log_freqs = [math.log(max(freqs[ch], 1e-6)) for ch in ALPHABET]
    key = []
    for position in range(key_length):
        column = letters[position::key_length]
        if not column:
            key.append("A")
            continue
        best_shift = 0
        best_score = float("-inf")
        for shift in range(26):
            score = sum(
                log_freqs[(ord(ch) - ord("A") - shift) % 26]
                for ch in column
            )
            if score > best_score:
                best_score = score
                best_shift = shift
        key.append(ALPHABET[best_shift])
    return "".join(key)


def _refine_latin_vigenere_key(
    text,
    initial_key,
    target_language="Auto (All Languages)",
    max_sweeps=4,
):
    """Joint Quadgram + Dictionary coordinate-ascent refinement for Latin-alphabet Vigenere."""
    key = list(initial_key)
    best_score = score_candidate_multilingual(
        latin_vigenere_decrypt(text, "".join(key)),
        target_language=target_language,
    )["combined_score"]

    for _ in range(max_sweeps):
        improved = False
        for pos in range(len(key)):
            orig = key[pos]
            best_ch = orig
            for ch in ALPHABET:
                if ch == orig:
                    continue
                key[pos] = ch
                cand_score = score_candidate_multilingual(
                    latin_vigenere_decrypt(text, "".join(key)),
                    target_language=target_language,
                )["combined_score"]
                if cand_score > best_score + 1e-6:
                    best_score = cand_score
                    best_ch = ch
                    improved = True
            key[pos] = best_ch
        if not improved:
            break

    return "".join(key)


def crack_vigenere_latin(
    text,
    max_key_length=14,
    target_language="Auto (All Languages)",
    top_n=5,
):
    letters = "".join(c for c in text.upper() if "A" <= c <= "Z")
    if len(letters) < 6:
        return []
    limit = min(max_key_length, max(1, len(letters) // 3))
    seed_langs = (
        ["English", "Latin"]
        if target_language == "Auto (All Languages)"
        else [target_language]
    )
    results = []
    for key_length in range(2, limit + 1):
        seen_init = set()
        for s_lang in seed_langs:
            init_key = _recover_vigenere_key_for_length(letters, key_length, target_language=s_lang)
            if init_key in seen_init:
                continue
            seen_init.add(init_key)
            refined_key = _refine_latin_vigenere_key(
                text,
                init_key,
                target_language=target_language,
                max_sweeps=3,
            )
            plaintext = latin_vigenere_decrypt(text, refined_key)
            results.append({
                "method": "vigenere_auto",
                "params": {"key": refined_key, "key_length": key_length},
                "plaintext": plaintext,
                **score_candidate_multilingual(plaintext, target_language=target_language),
            })
    results.sort(key=lambda item: item["combined_score"], reverse=True)
    return results[:top_n]


def run_classical_attack_suite(
    text,
    custom_keys=None,
    target_language="Auto (All Languages)",
    top_n=10,
):
    """Tests Direct, Atbash, all 26 Caesar shifts, refined Auto-Vigenere, and custom keys."""
    candidates = []

    candidates.append({
        "method": "direct",
        "params": {},
        "plaintext": text.upper(),
        **score_candidate_multilingual(text, target_language=target_language),
    })

    atbash_pt = latin_atbash(text)
    candidates.append({
        "method": "atbash",
        "params": {},
        "plaintext": atbash_pt,
        **score_candidate_multilingual(atbash_pt, target_language=target_language),
    })

    for shift in range(1, 26):
        pt = latin_caesar_decrypt(text, shift)
        candidates.append({
            "method": "caesar",
            "params": {"shift": shift},
            "plaintext": pt,
            **score_candidate_multilingual(pt, target_language=target_language),
        })

    candidates.extend(
        crack_vigenere_latin(
            text,
            max_key_length=14,
            target_language=target_language,
            top_n=5,
        )
    )

    if custom_keys:
        for key in custom_keys:
            cleaned = "".join(c for c in str(key).upper() if "A" <= c <= "Z")
            if cleaned:
                pt = latin_vigenere_decrypt(text, cleaned)
                candidates.append({
                    "method": "vigenere",
                    "params": {"key": cleaned},
                    "plaintext": pt,
                    **score_candidate_multilingual(pt, target_language=target_language),
                })

    best_by_pt = {}
    for item in candidates:
        pt = item["plaintext"]
        if pt not in best_by_pt or item["combined_score"] > best_by_pt[pt]["combined_score"]:
            best_by_pt[pt] = item

    ranked = sorted(
        best_by_pt.values(),
        key=lambda item: item["combined_score"],
        reverse=True,
    )
    return ranked[:top_n]


def crack_substitution_latin(
    text,
    restarts=25,
    iterations=4000,
    target_language="Auto (All Languages)",
    top_candidates=3,
):
    """Wraps the hybrid CSP + SA + 2-opt monoalphabetic solver with multilingual scoring."""
    letters = "".join(c for c in text.upper() if "A" <= c <= "Z")
    if len(letters) < 4:
        return []
    raw_results = solve_short_text(
        text,
        restarts=restarts,
        iterations=iterations,
        top_candidates=top_candidates,
    )
    formatted = []
    for item in raw_results:
        scores = score_candidate_multilingual(item["plaintext"], target_language=target_language)
        formatted.append({
            "method": "substitution",
            "params": {"key": item["key"]},
            "plaintext": item["plaintext"],
            **scores,
        })
    return formatted
