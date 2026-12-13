# =====================================
# CICADA RESEARCH ENGINE
# FULL-APP TOOL REGISTRY FOR AUTONOMOUS GEMINI AI
# Exposes ALL modules/pages of Cicada Research Engine as callable tools!
# Version 1.0.0
# =====================================

import math
import sqlite3
from pathlib import Path

from analysis_engine import (
    analyze_text,
    autocorrelation,
    entropy,
    index_of_coincidence,
    period_analysis,
)
from cipher_engine import (
    batch_affine_sweep_runes,
    batch_dictionary_vigenere_runes,
    batch_sequence_shift_sweep_runes,
    crack_substitution_latin,
    crack_substitution_runes,
    crack_vigenere_runes,
    execute_cipher_spec,
    rune_running_key,
    run_classical_attack_suite,
    run_liber_primus_attack_suite,
    score_candidate_multilingual,
    two_page_difference_analysis,
)
from gematria import (
    RUNE_TO_INDEX,
    contains_runes,
    gematria_sum,
    is_prime,
    runes_to_latin,
)
from languages import LANGUAGE_OPTIONS
from quadgram_model import CPU_WORKERS, analyze_quadgram_profile
from research_storage import (
    DB_PATH,
    get_liber_primus_page,
    get_liber_primus_pages,
)
from sequence_engine import analyze_rune_sequence


ENCYCLOPEDIA_PATH = Path(__file__).parent / "CICADA_3301_ENCYCLOPEDIA.md"

TOOL_CATALOG_DESCRIPTION = """
Available Cicada Research Engine Tools (call any of these by name with args):
1. text_analysis(max_period=25, max_shift=35)
   -> Full statistical profile on clean runes/letters: IC, entropy, frequency, top periods, autocorrelation, repeated sequences.
2. gematria_primus()
   -> Full Gematria Primus analysis: rune count, total prime sum + primality/emirp check, per-word prime sums (how many words sum to primes!), mod-29 differences, signed differences, repeated rune blocks, direct transliteration.
3. quadgram_diagnostics(text_override="", gematria_mode=true, window_size=24)
   -> Runs v5.0 1/2/3/4/5-gram model: perplexity, Z-score vs random, top quadgrams & pentagrams, and sliding-window hot spots (detects partial decryption or key drift!).
4. page_library_read(page_code="LP-16")
   -> Loads another page from the 74-page Liber Primus Page Library (e.g. LP-00..LP-57 or LP-SOLVED-01..15) and returns its rune count, IC, Gematria sum, and excerpt.
5. page_comparison(page_codes=["LP-16", "LP-28", "LP-40"])
   -> Compares the target page against specified library pages: cosine similarity, shared repeated rune sequences, AND two-time-pad difference test (A - B mod 29 IC across offsets 0..3) to detect shared running keys!
6. running_key_page_test(key_page_code="LP-SOLVED-01", mode="subtract", offset=0, atbash_first=false, language="Auto (All Languages)")
   -> Uses another Liber Primus page from Page Library as a non-repeating mod-29 running key against the target page!
7. cipher_sweep(language="Auto (All Languages)", custom_keys=[])
   -> Runs the full 16-thread NumPy SIMD attack suite (Direct, Atbash, Reverse, Caesar, 812 Affine, 2400 Totient/Prime/Fib, 80,000+ dictionary Vigenere, Auto-Vigenere) in the chosen language.
8. dictionary_vigenere_simd(language="Latin", min_len=3, max_len=14, include_atbash=true)
   -> Runs the 16-thread NumPy SIMD 80,000-key dictionary Vigenere attack targeting a specific language (English, Latin, Old English, Old Norse, Ancient Greek, Hebrew (Translit), or Auto).
9. deep_sequence_shifts(max_offset=1200, language="Auto (All Languages)")
   -> Deep NumPy SIMD sweep of Totient phi(p_k), Prime p_k, and Fibonacci shifts across offsets 0..max_offset (direct & Atbash).
10. custom_cipher_test(method="vigenere", key="", shift=0, a=1, b=0, offset=0, mode="subtract", skip_f=false, atbash_first=false, language="Auto (All Languages)")
   -> Executes any exact cipher hypothesis (vigenere, autokey, caesar, atbash, atbash_caesar, reverse, affine, totient_shift, prime_shift, fibonacci_shift, auto_vigenere, quadgram_window_scan).
11. substitution_solver(language="Auto (All Languages)", restarts=12)
   -> Runs the hybrid Word-Pattern CSP + 16-thread SA + 2-opt monoalphabetic substitution solver (29-rune or 26-letter Latin).
12. knowledge_base_query(limit=12)
   -> Reads recent hypotheses and experiments from research.db so you do not duplicate already-refuted experiments.
13. cicada_encyclopedia_lookup(topic="solved ciphers")
   -> Queries the embedded Cicada 3301 & Liber Primus Encyclopedia (2012-2017 puzzle history, PGP 7A35090F, Mabinogion/Agrippa/Blake/Crowley references, all solved Liber Primus ciphers & keys, skip-F, Euler totient, emirps, and unsolved LP2 hypotheses).
14. cicada_authorial_ciphers(custom_keys=[], language="Auto (All Languages)")
   -> Runs Cicada 3301's signature authorial cipher suite powered by quadgram_model v5.0 SIMD: dynamic beam-search skip-F Totient & Vigenere, Emirps, Iterated Totient, Prime Squares/Gaps, Totient+Shift, Progressive Caesar, Gematria Prime Autokey, Word/Line-Reset keys, Boustrophedon snake lines, Word-Reverse, Rail-Fence, and Cicada Prose Running-Key!
""".strip()


def _find_page_by_code(page_code):
    code_upper = str(page_code).strip().upper()
    for meta in get_liber_primus_pages():
        if meta["page_code"].upper() == code_upper:
            return get_liber_primus_page(meta["id"])
    return None


def _cosine_sim(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    return round(dot / (na * nb), 4) if na and nb else 0.0


def _is_emirp(n):
    if not is_prime(n):
        return False
    rev = int(str(n)[::-1])
    return rev != n and is_prime(rev)


def _extract_rune_words(text):
    words = []
    cur = []
    for ch in text:
        if ch in RUNE_TO_INDEX:
            cur.append(ch)
        else:
            if cur:
                words.append("".join(cur))
                cur = []
    if cur:
        words.append("".join(cur))
    return words


def execute_engine_tool(tool_name, args, target_text, default_language="Auto (All Languages)"):
    """
    Executes ANY of the 12 Cicada Research Engine tools safely and returns:
      {"tool": tool_name, "args": args, "ok": bool, "result": dict, "candidates": list}
    """
    name = str(tool_name).strip().lower()
    args = args if isinstance(args, dict) else {}
    lang = args.get("language") or default_language
    if lang not in LANGUAGE_OPTIONS:
        lang = default_language

    candidates = []

    try:
        if name == "text_analysis":
            max_p = min(40, max(5, int(args.get("max_period", 25))))
            max_s = min(60, max(5, int(args.get("max_shift", 35))))
            stats = analyze_text(target_text)
            periods = period_analysis(target_text, max_period=max_p)[:10]
            ac = sorted(
                autocorrelation(target_text, max_shift=max_s),
                key=lambda x: x["percentage"],
                reverse=True,
            )[:10]
            clean_runes = [c for c in target_text if c in RUNE_TO_INDEX]
            doublets = sum(
                1 for i in range(len(clean_runes) - 1)
                if clean_runes[i] == clean_runes[i + 1]
            ) if len(clean_runes) >= 2 else 0
            doublet_pct = round(doublets / max(1, len(clean_runes) - 1) * 100, 2) if len(clean_runes) >= 2 else 0.0
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "character_count": stats["character_count"],
                    "unique_characters": stats["unique_characters"],
                    "index_of_coincidence": stats["index_of_coincidence"],
                    "entropy": stats["entropy"],
                    "doublet_count": doublets,
                    "doublet_rate_pct": doublet_pct,
                    "expected_random_doublet_pct": 3.45 if clean_runes else 3.85,
                    "top_periods": periods,
                    "top_autocorrelation": ac,
                    "top_repeated": dict(list(stats["repeated_sequences"].items())[:12]),
                },
                "candidates": [],
            }

        if name == "gematria_primus":
            if not contains_runes(target_text):
                return {"tool": name, "args": args, "ok": False, "result": {"error": "Target text contains no runes."}, "candidates": []}
            seq = analyze_rune_sequence(target_text)
            gsum = gematria_sum(target_text)["sum"]
            rune_words = _extract_rune_words(target_text)
            word_sums = [gematria_sum(w)["sum"] for w in rune_words]
            prime_words = [
                {"pos": i, "runes": w, "sum": s, "emirp": _is_emirp(s)}
                for i, (w, s) in enumerate(zip(rune_words, word_sums))
                if is_prime(s)
            ]
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "rune_count": seq.get("rune_count", 0),
                    "word_count": len(rune_words),
                    "total_gematria_sum": gsum,
                    "total_sum_is_prime": is_prime(gsum),
                    "total_sum_is_emirp": _is_emirp(gsum),
                    "total_sum_mod_29": gsum % 29,
                    "total_sum_mod_3301": gsum % 3301,
                    "prime_sum_words_count": len(prime_words),
                    "prime_sum_words_ratio": round(len(prime_words) / max(1, len(rune_words)), 3),
                    "sample_prime_sum_words": prime_words[:10],
                    "top_repeated_runes": seq.get("repeated_sequences", [])[:10],
                    "difference_frequency_top": sorted(
                        seq.get("difference_frequency", {}).items(),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )[:8],
                    "direct_transliteration_sample": runes_to_latin(target_text, True)[:260],
                },
                "candidates": [],
            }

        if name == "quadgram_diagnostics":
            override = str(args.get("text_override", "")).strip()
            g_mode = bool(args.get("gematria_mode", contains_runes(target_text)))
            win = min(60, max(12, int(args.get("window_size", 24))))
            text_to_scan = override if override else (
                runes_to_latin(target_text, True) if contains_runes(target_text) else target_text
            )
            diag = analyze_quadgram_profile(text_to_scan, gematria_mode=g_mode, window_size=win)
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": diag,
                "candidates": [],
            }

        if name == "page_library_read":
            code = str(args.get("page_code", "")).strip()
            page = _find_page_by_code(code)
            if not page:
                available = [p["page_code"] for p in get_liber_primus_pages()[:20]]
                return {
                    "tool": name,
                    "args": args,
                    "ok": False,
                    "result": {"error": f"Page '{code}' not found.", "sample_codes": available},
                    "candidates": [],
                }
            tr = page["transcription"]
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "page_code": page["page_code"],
                    "title": page["title"],
                    "rune_count": sum(1 for c in tr if c in RUNE_TO_INDEX),
                    "ic": index_of_coincidence(tr),
                    "entropy": entropy(tr),
                    "gematria_sum": gematria_sum(tr)["sum"],
                    "excerpt": tr[:220],
                },
                "candidates": [],
            }

        if name == "page_comparison":
            codes = args.get("page_codes") or []
            if isinstance(codes, str):
                codes = [c.strip() for c in codes.split(",") if c.strip()]
            codes = codes[:6]
            target_seq = analyze_rune_sequence(target_text) if contains_runes(target_text) else None
            target_vec = (
                [item["percentage"] for item in target_seq["distribution"]]
                if target_seq and "distribution" in target_seq else None
            )
            target_reps = {
                item["runes"]
                for item in (target_seq.get("repeated_sequences", []) if target_seq else [])
                if item["length"] >= 3
            }

            comparisons = []
            for code in codes:
                page = _find_page_by_code(code)
                if not page:
                    continue
                other_tr = page["transcription"]
                other_seq = analyze_rune_sequence(other_tr)
                if "error" in other_seq:
                    continue
                other_vec = [item["percentage"] for item in other_seq["distribution"]]
                sim = _cosine_sim(target_vec, other_vec) if target_vec else 0.0
                other_reps = {
                    item["runes"]
                    for item in other_seq.get("repeated_sequences", [])
                    if item["length"] >= 3
                }
                # Two-time-pad / shared running-key difference test across offsets 0..3
                best_diff = max(
                    (two_page_difference_analysis(target_text, other_tr, offset=off) for off in range(4)),
                    key=lambda d: max(d["diff_ic"], d["sum_ic"]),
                )
                comparisons.append({
                    "page_code": page["page_code"],
                    "rune_count": other_seq["rune_count"],
                    "ic": index_of_coincidence(other_tr),
                    "gematria_sum": gematria_sum(other_tr)["sum"],
                    "cosine_similarity": sim,
                    "shared_sequences": sorted(target_reps & other_reps, key=len, reverse=True)[:5],
                    "two_page_diff_test": best_diff,
                })
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {"comparisons": comparisons},
                "candidates": [],
            }

        if name == "running_key_page_test":
            code = str(args.get("key_page_code", "")).strip()
            page = _find_page_by_code(code)
            if not page:
                return {"tool": name, "args": args, "ok": False, "result": {"error": f"Key page '{code}' not found."}, "candidates": []}
            mode = str(args.get("mode", "subtract")).lower()
            offset = max(0, int(args.get("offset", 0)))
            atb = bool(args.get("atbash_first", False))
            decoded = rune_running_key(
                target_text,
                page["transcription"],
                mode=mode,
                offset=offset,
                atbash_first=atb,
            )
            raw_lat = runes_to_latin(decoded, preserve_separators=True)
            scores = score_candidate_multilingual(raw_lat, target_language=lang, gematria_mode=True)
            cand = {
                "source": f"AI Tool: running_key_page_test ({code})",
                "method": "running_key_page",
                "params": {"key_page": code, "mode": mode, "offset": offset, "atbash_first": atb},
                "plaintext": raw_lat,
                **scores,
            }
            candidates.append(cand)
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "key_page": code,
                    "language": cand.get("language", lang),
                    "likelihood": cand["likelihood"],
                    "combined_score": cand["combined_score"],
                    "quadgram_score": cand["quadgram_score"],
                    "dictionary_score": cand["dictionary_score"],
                    "plaintext_sample": raw_lat[:200],
                },
                "candidates": candidates,
            }

        if name == "cipher_sweep":
            ckeys = args.get("custom_keys") or []
            if isinstance(ckeys, str):
                ckeys = [k.strip() for k in ckeys.split(",") if k.strip()]
            if contains_runes(target_text):
                res = run_liber_primus_attack_suite(
                    target_text,
                    custom_keys=ckeys,
                    target_language=lang,
                    top_n=6,
                )
            else:
                res = run_classical_attack_suite(
                    target_text,
                    custom_keys=ckeys,
                    target_language=lang,
                    top_n=6,
                )
            for item in res:
                candidates.append({"source": f"AI Tool: cipher_sweep ({lang})", **item})
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "top_results": [
                        {
                            "language": r.get("language"),
                            "method": r["method"],
                            "params": r["params"],
                            "likelihood": r["likelihood"],
                            "combined_score": r["combined_score"],
                            "dictionary_score": r["dictionary_score"],
                            "plaintext_sample": r["plaintext"][:150],
                        }
                        for r in res[:4]
                    ]
                },
                "candidates": candidates,
            }

        if name == "dictionary_vigenere_simd":
            min_l = max(3, int(args.get("min_len", 3)))
            max_l = min(14, max(min_l, int(args.get("max_len", 14))))
            inc_atb = bool(args.get("include_atbash", True))
            res = batch_dictionary_vigenere_runes(
                target_text,
                min_len=min_l,
                max_len=max_l,
                include_atbash=inc_atb,
                target_language=lang,
                top_n=5,
            )
            for item in res:
                candidates.append({"source": f"AI Tool: dict_vigenere_simd ({lang})", **item})
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "cpu_threads": CPU_WORKERS,
                    "top_results": [
                        {
                            "language": r.get("language"),
                            "params": r["params"],
                            "likelihood": r["likelihood"],
                            "combined_score": r["combined_score"],
                            "dictionary_score": r["dictionary_score"],
                            "plaintext_sample": r["plaintext"][:150],
                        }
                        for r in res[:4]
                    ],
                },
                "candidates": candidates,
            }

        if name == "deep_sequence_shifts":
            max_off = min(2000, max(50, int(args.get("max_offset", 1200))))
            res = batch_sequence_shift_sweep_runes(
                target_text,
                max_offset=max_off,
                target_language=lang,
                top_n=5,
            )
            for item in res:
                candidates.append({"source": f"AI Tool: deep_sequence_shifts (0..{max_off})", **item})
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "max_offset_tested": max_off,
                    "top_results": [
                        {
                            "language": r.get("language"),
                            "method": r["method"],
                            "params": r["params"],
                            "likelihood": r["likelihood"],
                            "combined_score": r["combined_score"],
                            "plaintext_sample": r["plaintext"][:150],
                        }
                        for r in res[:4]
                    ],
                },
                "candidates": candidates,
            }

        if name == "custom_cipher_test":
            res = execute_cipher_spec(target_text, args, target_language=lang)
            candidates.append({"source": "AI Tool: custom_cipher_test", **res})
            summary = {
                "language": res.get("language"),
                "method": res["method"],
                "params": res["params"],
                "likelihood": res["likelihood"],
                "combined_score": res["combined_score"],
                "quadgram_score": res["quadgram_score"],
                "dictionary_score": res["dictionary_score"],
                "plaintext_sample": res["plaintext"][:180],
            }
            if "quadgram_profile" in res:
                summary["quadgram_profile"] = res["quadgram_profile"]
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": summary,
                "candidates": candidates,
            }

        if name == "substitution_solver":
            restarts = min(20, max(4, int(args.get("restarts", 10))))
            if contains_runes(target_text):
                res = crack_substitution_runes(
                    target_text,
                    restarts=restarts,
                    iterations=1800,
                    target_language=lang,
                    top_n=3,
                )
            else:
                res = crack_substitution_latin(
                    target_text,
                    restarts=restarts,
                    iterations=2500,
                    target_language=lang,
                    top_candidates=3,
                )
            for item in res:
                candidates.append({"source": f"AI Tool: substitution_solver ({lang})", **item})
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "top_results": [
                        {
                            "language": r.get("language"),
                            "likelihood": r["likelihood"],
                            "combined_score": r["combined_score"],
                            "dictionary_score": r["dictionary_score"],
                            "plaintext_sample": r["plaintext"][:160],
                        }
                        for r in res
                    ]
                },
                "candidates": candidates,
            }

        if name == "knowledge_base_query":
            lim = min(25, max(3, int(args.get("limit", 12))))
            if not Path(DB_PATH).exists():
                return {"tool": name, "args": args, "ok": True, "result": {"hypotheses": [], "experiments": []}, "candidates": []}
            with sqlite3.connect(DB_PATH) as db:
                db.row_factory = sqlite3.Row
                hyps = db.execute(
                    "SELECT id, researcher, status, content FROM hypotheses ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
                exps = db.execute(
                    "SELECT id, title, created_at FROM experiments ORDER BY id DESC LIMIT ?",
                    (min(lim, 10),),
                ).fetchall()
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "hypotheses": [dict(r) for r in hyps],
                    "experiments": [dict(r) for r in exps],
                },
                "candidates": [],
            }

        if name == "cicada_encyclopedia_lookup":
            topic = str(args.get("topic", "")).strip().lower()
            if not ENCYCLOPEDIA_PATH.exists():
                return {
                    "tool": name,
                    "args": args,
                    "ok": False,
                    "result": {"error": "Encyclopedia file not found."},
                    "candidates": [],
                }
            full_md = ENCYCLOPEDIA_PATH.read_text(encoding="utf-8")
            sections = [s.strip() for s in full_md.split("\n## ") if s.strip()]
            matched = []
            if topic:
                tokens = [t for t in topic.split() if len(t) >= 2]
                for sec in sections:
                    low = sec.lower()
                    if any(tok in low for tok in tokens):
                        matched.append(sec[:1200])
            if not matched:
                matched = [s[:900] for s in sections[:4]]
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "topic": topic or "overview",
                    "matched_sections_count": len(matched),
                    "excerpts": matched[:3],
                },
                "candidates": [],
            }

        if name == "cicada_authorial_ciphers":
            from cicada_ciphers import run_cicada_authorial_suite

            ckeys = args.get("custom_keys") or []
            if isinstance(ckeys, str):
                ckeys = [k.strip() for k in ckeys.split(",") if k.strip()]
            res = run_cicada_authorial_suite(
                target_text,
                custom_keys=ckeys,
                target_language=lang,
                top_n=6,
            )
            for item in res:
                candidates.append({"source": "AI Tool: cicada_authorial_ciphers", **item})
            return {
                "tool": name,
                "args": args,
                "ok": True,
                "result": {
                    "top_results": [
                        {
                            "language": r.get("language"),
                            "method": r["method"],
                            "params": r["params"],
                            "likelihood": r["likelihood"],
                            "combined_score": r["combined_score"],
                            "quadgram_score": r["quadgram_score"],
                            "dictionary_score": r["dictionary_score"],
                            "plaintext_sample": r["plaintext"][:160],
                        }
                        for r in res[:4]
                    ]
                },
                "candidates": candidates,
            }

        return {
            "tool": name,
            "args": args,
            "ok": False,
            "result": {"error": f"Unknown tool: {tool_name}"},
            "candidates": [],
        }

    except Exception as exc:
        return {
            "tool": name,
            "args": args,
            "ok": False,
            "result": {"error": str(exc)},
            "candidates": [],
        }
