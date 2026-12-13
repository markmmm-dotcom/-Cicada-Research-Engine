# =====================================
# CICADA RESEARCH ENGINE
# AUTHORIAL CICADA 3301 / LIBER PRIMUS CIPHER SOLVER
# Powered by quadgram_model v5.0 (NumPy SIMD + 1-5 Grams + 6 Languages)
# Version 1.0.0
# =====================================

import numpy as np

from gematria import (
    GEMATRIA,
    INDEX_TO_RUNE,
    MODULUS,
    RUNE_TO_INDEX,
    contains_runes,
    generate_primes,
    is_prime,
    latin_to_indices,
    runes_to_latin,
)
from quadgram_model import (
    _CICADA_DOMAIN_PROSE,
    score_rune_indices_batch,
)


INDEX_TO_PRIME = np.array([item["prime"] for item in GEMATRIA], dtype=np.int32)

# Known Cicada 3301 interrupted-key candidates (historical + thematic)
INTERRUPTED_KEYS = [
    "DIVINITY",
    "FIRFUMFERENFE",
    "CIRCUMFERENCE",
    "YAHEOOPYJ",
    "CONSUMPTION",
    "WELCOME",
    "INSTAR",
    "EMERGENCE",
    "PILGRIM",
    "WISDOM",
    "PARABLE",
    "PRIMUS",
    "CICADA",
    "VERITAS",
    "SAPIENTIA",
]


def generate_emirps(count):
    """Generates the first `count` emirps (primes whose decimal reversal is a different prime)."""
    emirps = []
    n = 13
    while len(emirps) < count:
        if is_prime(n):
            rev = int(str(n)[::-1])
            if rev != n and is_prime(rev):
                emirps.append(n)
        n += 2
    return emirps


def _euler_totient(n):
    if n <= 1:
        return 1
    result = n
    p = 2
    temp = n
    while p * p <= temp:
        if temp % p == 0:
            while temp % p == 0:
                temp //= p
            result -= result // p
        p += 1
    if temp > 1:
        result -= result // temp
    return result


def _reinsert_runes(original_text, decoded_indices):
    """Rebuilds rune string preserving original punctuation/delimiters."""
    out = []
    pos = 0
    for ch in original_text:
        if ch in RUNE_TO_INDEX:
            out.append(INDEX_TO_RUNE[int(decoded_indices[pos]) % MODULUS])
            pos += 1
        else:
            out.append(ch)
    return "".join(out)


def _extract_rune_array(rune_text):
    return np.array(
        [RUNE_TO_INDEX[c] for c in rune_text if c in RUNE_TO_INDEX],
        dtype=np.int32,
    )


# =====================================
# 1. DYNAMIC INTERRUPTED-KEY (SKIP-F) BEAM SOLVER
# Solves authentic Cicada 3301 pages where SOME plaintext 'F' runes skip
# advancing the key while ciphertext 'F' runes from wrap-around do NOT!
# =====================================

def solve_interrupted_stream(
    rune_text,
    key_stream,
    interrupter_idx=0,
    mode="subtract",
    atbash_first=False,
    beam_width=24,
    language="English",
):
    """
    Beam-search interrupted-key decryptor guided by quadgram_model v5.0 SIMD!
    Whenever a rune could be an unencrypted interrupter (default: ᚠ / F, index 0)
    that paused the key stream, branches BOTH (advance key vs skip-F) and keeps
    the highest-scoring paths in quadgram space!
    """
    rune_arr = _extract_rune_array(rune_text)
    n = len(rune_arr)
    if n < 4 or len(key_stream) == 0:
        return rune_text, []

    work = (MODULUS - 1) - rune_arr if atbash_first else rune_arr.copy()
    klen = len(key_stream)
    sign = 1 if mode == "add" else -1

    # Find positions where ciphertext rune == interrupter_idx (candidate skip positions)
    f_positions = [i for i in range(n) if int(work[i]) == interrupter_idx]

    # Segment between candidate F-positions so beam only branches at actual F runes!
    # State: (key_pos, decoded_list, skipped_positions)
    beam = [(0, [], [])]
    cursor = 0

    for f_pos in f_positions:
        # Advance deterministically from cursor up to f_pos
        seg_len = f_pos - cursor
        next_beam = []

        for k_pos, dec, skips in beam:
            seg_dec = list(dec)
            kp = k_pos
            for j in range(seg_len):
                c_val = int(work[cursor + j])
                shift = int(key_stream[kp % klen])
                seg_dec.append((c_val + sign * shift) % MODULUS)
                kp += 1

            # Branch A: Do NOT skip at f_pos (decrypt normally, advance key)
            c_f = int(work[f_pos])
            shift_f = int(key_stream[kp % klen])
            dec_a = seg_dec + [(c_f + sign * shift_f) % MODULUS]
            next_beam.append((kp + 1, dec_a, skips))

            # Branch B: SKIP at f_pos (leave as interrupter rune, do NOT advance key!)
            dec_b = seg_dec + [interrupter_idx]
            next_beam.append((kp, dec_b, skips + [f_pos]))

        # Prune beam using fast vectorized SIMD quadgram scoring once prefix >= 8 runes
        if len(next_beam) > beam_width and f_pos >= 7:
            # Look ahead up to 12 runes with normal decoding to evaluate branch quality accurately!
            look = min(n, f_pos + 12)
            eval_rows = []
            for kp, dec, _ in next_beam:
                row = list(dec)
                tkp = kp
                for j in range(f_pos + 1, look):
                    row.append((int(work[j]) + sign * int(key_stream[tkp % klen])) % MODULUS)
                    tkp += 1
                eval_rows.append(row)
            mat = np.array(eval_rows, dtype=np.int32)
            scores = score_rune_indices_batch(mat, language=language)
            top_idx = np.argsort(scores)[-beam_width:][::-1]
            beam = [next_beam[int(i)] for i in top_idx]
        else:
            beam = next_beam[:beam_width]

        cursor = f_pos + 1

    # Finish remaining tail from cursor..n for every surviving beam path
    final_rows = []
    final_skips = []
    for kp, dec, skips in beam:
        row = list(dec)
        tkp = kp
        for j in range(cursor, n):
            row.append((int(work[j]) + sign * int(key_stream[tkp % klen])) % MODULUS)
            tkp += 1
        final_rows.append(row)
        final_skips.append(skips)

    mat = np.array(final_rows, dtype=np.int32)
    scores = score_rune_indices_batch(mat, language=language)
    best_i = int(np.argmax(scores))
    return _reinsert_runes(rune_text, final_rows[best_i]), final_skips[best_i]


# =====================================
# 2. PROGRESSIVE CAESAR & QUADRATIC POLYNOMIAL SHIFTS (SIMD)
# P_i = (C_i - (s0 + d*i)) mod 29  (all 841 combos in ~4ms!)
# =====================================

def sweep_progressive_caesar_runes(rune_text, language="English", top_n=4):
    rune_arr = _extract_rune_array(rune_text)
    n = len(rune_arr)
    if n < 6:
        return []

    atb_arr = (MODULUS - 1) - rune_arr
    pos = np.arange(n, dtype=np.int32)[np.newaxis, :]

    params = [(s0, step) for s0 in range(MODULUS) for step in range(1, MODULUS)]
    s0_vec = np.array([p[0] for p in params], dtype=np.int32)[:, np.newaxis]
    st_vec = np.array([p[1] for p in params], dtype=np.int32)[:, np.newaxis]
    shifts = (s0_vec + st_vec * pos) % MODULUS

    results = []
    for atb_flag, base in ((False, rune_arr), (True, atb_arr)):
        batch = (base[np.newaxis, :] - shifts) % MODULUS
        scores = score_rune_indices_batch(batch, language=language)
        best_idx = np.argsort(scores)[-top_n:][::-1]
        for idx in best_idx:
            s0, step = params[int(idx)]
            results.append((
                float(scores[int(idx)]),
                "progressive_caesar",
                {"start_shift": s0, "step": step, "atbash_first": atb_flag},
                _reinsert_runes(rune_text, batch[int(idx)]),
            ))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_n]


# =====================================
# 3. CICADA MATHEMATICAL STREAMS (EMIRPS, ITERATED TOTIENT, PRIME GAPS, PRIME SQUARES)
# =====================================

def sweep_cicada_number_theory_streams(rune_text, max_offset=200, language="English", top_n=6):
    """
    Tests signature Cicada 3301 number-theory shift streams via NumPy SIMD:
      - Emirp stream (13, 17, 31, 37, 71, 73, 79, 97...) mod 29
      - Emirp totient phi(emirp) = emirp - 1 mod 29
      - Iterated Euler totient phi(phi(p_k)) mod 29
      - Prime squares p_k^2 mod 29
      - Prime gaps (p_{k+1} - p_k) mod 29
      - Totient + constant shift c (all c in 0..28, offsets 0..25!)
    """
    rune_arr = _extract_rune_array(rune_text)
    n = len(rune_arr)
    if n < 6:
        return []

    atb_arr = (MODULUS - 1) - rune_arr
    need = n + max_offset + 5
    primes = generate_primes(need + 2)
    emirps = generate_emirps(need + 2)

    streams = {
        "emirp_shift": np.array([e % MODULUS for e in emirps], dtype=np.int32),
        "emirp_totient_shift": np.array([(e - 1) % MODULUS for e in emirps], dtype=np.int32),
        "iterated_totient_shift": np.array([_euler_totient(p - 1) % MODULUS for p in primes], dtype=np.int32),
        "prime_square_shift": np.array([(p * p) % MODULUS for p in primes], dtype=np.int32),
        "prime_gap_shift": np.array([(primes[i + 1] - primes[i]) % MODULUS for i in range(need)], dtype=np.int32),
    }

    offsets = np.arange(0, max_offset + 1, dtype=np.int32)[:, np.newaxis]
    pos = np.arange(n, dtype=np.int32)[np.newaxis, :]
    win = offsets + pos

    candidates = []
    for name, st_arr in streams.items():
        st_win = st_arr[win]
        for atb_flag, base in ((False, rune_arr), (True, atb_arr)):
            for mode, batch in (
                ("subtract", (base[np.newaxis, :] - st_win) % MODULUS),
                ("add", (base[np.newaxis, :] + st_win) % MODULUS),
            ):
                scores = score_rune_indices_batch(batch, language=language)
                best_off = int(np.argmax(scores))
                candidates.append((
                    float(scores[best_off]),
                    name,
                    {"offset": best_off, "mode": mode, "atbash_first": atb_flag},
                    _reinsert_runes(rune_text, batch[best_off]),
                ))

    # Also test Totient(p_k) + extra constant shift c (0..28) for offsets 0..20
    tot_arr = np.array([(p - 1) % MODULUS for p in primes[:n + 25]], dtype=np.int32)
    extra_shifts = np.arange(1, MODULUS, dtype=np.int32)[:, np.newaxis]
    for off in range(0, 21):
        t_slice = tot_arr[off:off + n][np.newaxis, :]
        for atb_flag, base in ((False, rune_arr), (True, atb_arr)):
            batch = (base[np.newaxis, :] - t_slice - extra_shifts) % MODULUS
            scores = score_rune_indices_batch(batch, language=language)
            bi = int(np.argmax(scores))
            candidates.append((
                float(scores[bi]),
                "totient_plus_shift",
                {"offset": off, "extra_shift": bi + 1, "atbash_first": atb_flag},
                _reinsert_runes(rune_text, batch[bi]),
            ))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[:top_n]


# =====================================
# 4. GEMATRIA PRIME AUTOKEY & CUMULATIVE PRIME STREAM
# Shift at step i depends on the Gematria prime value of previous decrypted rune!
# =====================================

def sweep_gematria_prime_autokey(rune_text, language="English", top_n=4):
    """
    Tests Cicada-style Gematria Prime Autokey:
      P_i = (C_i - prime(P_{i-1})) mod 29  (and additive / cumulative-prime variants)
    across all 29 possible initial seed indices (0..28)!
    """
    rune_arr = _extract_rune_array(rune_text)
    n = len(rune_arr)
    if n < 6:
        return []

    atb_arr = (MODULUS - 1) - rune_arr
    results = []

    for atb_flag, base in ((False, rune_arr), (True, atb_arr)):
        for variant in ("prev_prime", "cum_prime"):
            for sign, mode in ((-1, "subtract"), (1, "add")):
                rows = np.zeros((MODULUS, n), dtype=np.int32)
                for seed in range(MODULUS):
                    p0 = (int(base[0]) + sign * seed) % MODULUS
                    rows[seed, 0] = p0
                    acc = int(INDEX_TO_PRIME[p0])
                    prev = p0
                    for i in range(1, n):
                        shift = (acc if variant == "cum_prime" else int(INDEX_TO_PRIME[prev])) % MODULUS
                        pi = (int(base[i]) + sign * shift) % MODULUS
                        rows[seed, i] = pi
                        prev = pi
                        acc += int(INDEX_TO_PRIME[pi])
                scores = score_rune_indices_batch(rows, language=language)
                best_seed = int(np.argmax(scores))
                results.append((
                    float(scores[best_seed]),
                    f"gematria_prime_autokey_{variant}",
                    {"seed": best_seed, "mode": mode, "atbash_first": atb_flag},
                    _reinsert_runes(rune_text, rows[best_seed]),
                ))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_n]


# =====================================
# 5. WORD-RESET / LINE-RESET VIGENERE & TOTIENT
# (Where the key resets at the start of every word or line!)
# =====================================

def sweep_boundary_reset_ciphers(rune_text, custom_keys=None, language="English", top_n=5):
    """
    Tests Cicada hypotheses where the Vigenere or Totient key RESETS
    at every word boundary ('-', '•', space) or line break ('/', '\n').
    """
    if not contains_runes(rune_text):
        return []

    primes = generate_primes(120)
    totients = [(p - 1) % MODULUS for p in primes]
    keys = list(INTERRUPTED_KEYS)
    if custom_keys:
        for k in custom_keys:
            if k and k not in keys:
                keys.append(k)

    decoded_batches = []
    meta = []

    def _apply_reset(text, key_indices, reset_chars):
        out = []
        k_pos = 0
        klen = len(key_indices)
        for ch in text:
            if ch in RUNE_TO_INDEX:
                idx = RUNE_TO_INDEX[ch]
                out.append((idx - key_indices[k_pos % klen]) % MODULUS)
                k_pos += 1
            elif ch in reset_chars:
                k_pos = 0
        return out

    for scope_name, rchars in (("word_reset", {"-", "•", "·", " ", "\n", "/", "."}), ("line_reset", {"\n", "/"})):
        # Totient reset per word / per line
        dec_t = _apply_reset(rune_text, totients, rchars)
        if len(dec_t) >= 4:
            decoded_batches.append(dec_t)
            meta.append((f"totient_{scope_name}", {"scope": scope_name}))
        # Vigenere key reset per word / per line
        for key in keys:
            k_idx = latin_to_indices(key)
            if not k_idx:
                continue
            dec_v = _apply_reset(rune_text, k_idx, rchars)
            if len(dec_v) >= 4:
                decoded_batches.append(dec_v)
                meta.append((f"vigenere_{scope_name}", {"key": key, "scope": scope_name}))

    if not decoded_batches:
        return []

    mat = np.array(decoded_batches, dtype=np.int32)
    scores = score_rune_indices_batch(mat, language=language)
    top_idx = np.argsort(scores)[-top_n:][::-1]
    return [
        (float(scores[int(i)]), meta[int(i)][0], meta[int(i)][1], _reinsert_runes(rune_text, decoded_batches[int(i)]))
        for i in top_idx
    ]


# =====================================
# 6. TRANSPOSITION LAYERS (BOUSTROPHEDON SNAKE, WORD-REVERSE, RAIL FENCE) + ATBASH/CAESAR
# =====================================

def _boustrophedon_text(rune_text):
    """Reverses every alternate line (snake / ox-plowing reading order)."""
    lines = rune_text.splitlines()
    if len(lines) < 2:
        lines = rune_text.split("/")
        sep = "/"
    else:
        sep = "\n"
    out = [line[::-1] if i % 2 == 1 else line for i, line in enumerate(lines)]
    return sep.join(out)


def _reverse_each_word(rune_text):
    out = []
    buf = []
    for ch in rune_text:
        if ch in RUNE_TO_INDEX:
            buf.append(ch)
        else:
            if buf:
                out.extend(reversed(buf))
                buf = []
            out.append(ch)
    if buf:
        out.extend(reversed(buf))
    return "".join(out)


def _rail_fence_decrypt(indices, rails):
    n = len(indices)
    if rails <= 1 or rails >= n:
        return list(indices)
    pattern = []
    r, dr = 0, 1
    for _ in range(n):
        pattern.append(r)
        if r == 0:
            dr = 1
        elif r == rails - 1:
            dr = -1
        r += dr
    rail_counts = [pattern.count(k) for k in range(rails)]
    rail_slices = []
    pos = 0
    for cnt in rail_counts:
        rail_slices.append(list(indices[pos:pos + cnt]))
        pos += cnt
    rail_ptrs = [0] * rails
    out = []
    for r_id in pattern:
        out.append(rail_slices[r_id][rail_ptrs[r_id]])
        rail_ptrs[r_id] += 1
    return out


def sweep_cicada_transpositions(rune_text, language="English", top_n=5):
    """
    Tests Boustrophedon (snake lines), Word-by-word reverse, and Rail-Fence (2..7)
    combined with Direct, Atbash, and all 29 Caesar shifts via NumPy SIMD!
    """
    rune_arr = _extract_rune_array(rune_text)
    n = len(rune_arr)
    if n < 8:
        return []

    trans_variants = [
        ("boustrophedon", _boustrophedon_text(rune_text), None),
        ("word_reverse", _reverse_each_word(rune_text), None),
    ]
    for rails in range(2, min(8, n)):
        rf_idx = _rail_fence_decrypt(rune_arr.tolist(), rails)
        trans_variants.append((f"rail_fence_{rails}", _reinsert_runes(rune_text, rf_idx), rails))

    shifts_29 = np.arange(MODULUS, dtype=np.int32)[:, np.newaxis]
    results = []
    for t_name, t_text, rails in trans_variants:
        t_arr = _extract_rune_array(t_text)
        if len(t_arr) != n:
            continue
        for atb_flag, base in ((False, t_arr), (True, (MODULUS - 1) - t_arr)):
            batch = (base[np.newaxis, :] - shifts_29) % MODULUS
            scores = score_rune_indices_batch(batch, language=language)
            best_s = int(np.argmax(scores))
            results.append((
                float(scores[best_s]),
                f"{t_name}_caesar",
                {"shift": best_s, "atbash_first": atb_flag},
                _reinsert_runes(t_text, batch[best_s]),
            ))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_n]


# =====================================
# 7. CICADA CORPUS RUNNING-KEY SWEEP
# Tests Cicada's own solved prose as a running key at offsets 0..len!
# =====================================

def sweep_cicada_prose_running_key(rune_text, language="English", top_n=4):
    rune_arr = _extract_rune_array(rune_text)
    n = len(rune_arr)
    if n < 8:
        return []

    prose_idx = np.array(latin_to_indices(_CICADA_DOMAIN_PROSE), dtype=np.int32)
    if len(prose_idx) <= n:
        return []

    max_off = min(400, len(prose_idx) - n)
    offsets = np.arange(0, max_off, dtype=np.int32)[:, np.newaxis]
    pos = np.arange(n, dtype=np.int32)[np.newaxis, :]
    key_win = prose_idx[offsets + pos]

    atb_arr = (MODULUS - 1) - rune_arr
    results = []
    for atb_flag, base in ((False, rune_arr), (True, atb_arr)):
        for mode, batch in (
            ("subtract", (base[np.newaxis, :] - key_win) % MODULUS),
            ("add", (base[np.newaxis, :] + key_win) % MODULUS),
        ):
            scores = score_rune_indices_batch(batch, language=language)
            bo = int(np.argmax(scores))
            results.append((
                float(scores[bo]),
                "cicada_prose_running_key",
                {"offset": bo, "mode": mode, "atbash_first": atb_flag},
                _reinsert_runes(rune_text, batch[bo]),
            ))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_n]


# =====================================
# UNIFIED AUTHORIAL CICADA 3301 SUITE
# =====================================

def run_cicada_authorial_suite(
    rune_text,
    custom_keys=None,
    target_language="Auto (All Languages)",
    top_n=10,
):
    """
    Runs ALL signature authorial Cicada 3301 ciphers powered by quadgram_model v5.0:
      1. Dynamic Beam-Search Interrupted-Key (skip-F) for Euler Totient phi(p_k) & Vigenere keys!
      2. Progressive Caesar (841 linear drift shifts, direct & Atbash)
      3. Number-Theory Streams (Emirps, Emirp Totients, Iterated Totients, Prime Squares, Prime Gaps, Totient+Shift)
      4. Gematria Prime Autokey (previous prime & cumulative prime sum)
      5. Word-Reset & Line-Reset Vigenere / Totient
      6. Transpositions (Boustrophedon snake lines, Word-reverse, Rail-Fence 2..7 + Atbash/Caesar)
      7. Cicada Prose Running-Key Sweep
    """
    from cipher_engine import _evaluate_rune_result

    if not contains_runes(rune_text):
        return []

    simd_lang = "English" if target_language == "Auto (All Languages)" else target_language
    raw_hits = []

    # 1. Dynamic Interrupted-Key (skip-F) Beam Search for Totient phi(p_k) & Cicada Vigenere Keys!
    n_runes = len(_extract_rune_array(rune_text))
    primes = generate_primes(max(5, n_runes + 10))
    totient_stream = [(p - 1) % MODULUS for p in primes]
    prime_stream = [p % MODULUS for p in primes]

    for stream_name, stream in (("totient_skip_f_beam", totient_stream), ("prime_skip_f_beam", prime_stream)):
        for atb_flag in (False, True):
            dec_text, skips = solve_interrupted_stream(
                rune_text,
                stream,
                interrupter_idx=0,
                mode="subtract",
                atbash_first=atb_flag,
                beam_width=20,
                language=simd_lang,
            )
            raw_hits.append((
                stream_name,
                {"atbash_first": atb_flag, "skipped_f_count": len(skips), "skipped_positions": skips[:10]},
                dec_text,
            ))

    keys_to_try = list(INTERRUPTED_KEYS)
    if custom_keys:
        for k in custom_keys:
            if k and k not in keys_to_try:
                keys_to_try.append(k)

    for key in keys_to_try:
        k_idx = latin_to_indices(key)
        if not k_idx:
            continue
        for atb_flag in (False, True):
            dec_text, skips = solve_interrupted_stream(
                rune_text,
                k_idx,
                interrupter_idx=0,
                mode="subtract",
                atbash_first=atb_flag,
                beam_width=16,
                language=simd_lang,
            )
            raw_hits.append((
                "vigenere_skip_f_beam",
                {"key": key, "atbash_first": atb_flag, "skipped_f_count": len(skips)},
                dec_text,
            ))

    # 2–7. Fast NumPy SIMD authorial sweeps
    for _, method, params, dec_text in sweep_progressive_caesar_runes(rune_text, language=simd_lang, top_n=4):
        raw_hits.append((method, params, dec_text))

    for _, method, params, dec_text in sweep_cicada_number_theory_streams(rune_text, max_offset=180, language=simd_lang, top_n=6):
        raw_hits.append((method, params, dec_text))

    for _, method, params, dec_text in sweep_gematria_prime_autokey(rune_text, language=simd_lang, top_n=4):
        raw_hits.append((method, params, dec_text))

    for _, method, params, dec_text in sweep_boundary_reset_ciphers(rune_text, custom_keys=custom_keys, language=simd_lang, top_n=4):
        raw_hits.append((method, params, dec_text))

    for _, method, params, dec_text in sweep_cicada_transpositions(rune_text, language=simd_lang, top_n=4):
        raw_hits.append((method, params, dec_text))

    for _, method, params, dec_text in sweep_cicada_prose_running_key(rune_text, language=simd_lang, top_n=3):
        raw_hits.append((method, params, dec_text))

    # Full exact multilingual + 5-gram + dictionary scoring on all finalists
    evaluated = [
        _evaluate_rune_result(method, params, dec_text, target_language=target_language)
        for method, params, dec_text in raw_hits
    ]

    best_by_pt = {}
    for item in evaluated:
        pt = item["plaintext"]
        if pt not in best_by_pt or item["combined_score"] > best_by_pt[pt]["combined_score"]:
            best_by_pt[pt] = item

    ranked = sorted(best_by_pt.values(), key=lambda x: x["combined_score"], reverse=True)
    return ranked[:top_n]
