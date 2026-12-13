# =====================================
# CICADA RESEARCH ENGINE
# AI RESEARCH TEAM (GEMINI API)
# Cryptographer | Pattern Hunter | Skeptic
# Version 1.0.0
# =====================================

import json
import math
import sqlite3
from pathlib import Path

from analysis_engine import analyze_text
from cipher_engine import (
    execute_cipher_spec,
    run_classical_attack_suite,
    run_liber_primus_attack_suite,
)
from engine_tools import TOOL_CATALOG_DESCRIPTION, execute_engine_tool
from gematria import (
    GEMATRIA,
    contains_runes,
    convert_to_indices,
    gematria_sum,
    runes_to_latin,
)
from gemini_client import (
    GeminiAPIError,
    generate_content,
    generate_with_image,
    get_default_model,
    parse_json_response,
)
from quadgram_model import CPU_WORKERS, analyze_quadgram_profile
from research_storage import (
    DB_PATH,
    get_liber_primus_page,
    get_liber_primus_pages,
)
from sequence_engine import analyze_rune_sequence


RESEARCHER_PROFILES = {
    "Cryptographer": {
        "description": "Studies cryptographic methods.",
        "system_instruction": (
            "You are the Cryptographer in the Cicada Research Engine, an expert in "
            "classical cryptanalysis and Cicada 3301's Liber Primus (Anglo-Saxon Futhorc "
            "runes mapped via the 29-rune Gematria Primus, primes 2..109, arithmetic mod 29). "
            "Known historical Cicada 3301 & Liber Primus facts from our embedded encyclopedia:\n"
            "- Official PGP key: 7A35090F. Historical book/text references: Mabinogion, "
            "Agrippa (William Gibson), The Book of the Law (Crowley), The Marriage of Heaven "
            "and Hell (William Blake), 3301.iso, Instar Emergence, prime dimensions 509x503.\n"
            "- Solved Liber Primus techniques: Direct Gematria, Atbash (28 - i), Caesar mod 29, "
            "Vigenere mod 29 (DIVINITY, FIRFUMFERENFE) with interrupted-key skip-F (rune ᚠ, idx 0), "
            "Euler totient shift phi(p_k) = p_k - 1 mod 29 (Page 56 An End), prime sums & emirps.\n"
            "- Unsolved LP2 pages (00-55) have IC ≈ 0.0345, entropy ≈ 4.80-4.85 bits; active "
            "hypotheses include running keys from books/pages, multi-layer transposition+shift, "
            "nonlinear prime/totient/hash streams, visual/steganographic keys, and dead languages.\n"
            "You can also query cicada_encyclopedia_lookup(topic=...) anytime.\n"
            "IMPORTANT: Liber Primus plaintexts or keys may be written in English OR in "
            "historical/dead languages: Latin, Old English (Anglo-Saxon — native to Futhorc), "
            "Old Norse, transliterated Ancient Greek, or transliterated Biblical Hebrew.\n"
            "You have direct access to our multi-core NumPy SIMD Quadgram Engine (running on "
            "all CPU threads). You receive real quadgram diagnostics (Z-scores, strongest "
            "quadgrams, sliding-window hot spots for drift detection) AND you can trigger "
            "heavy multi-core engine actions in proposed_tests: "
            "dictionary_vigenere_attack (40,000+ dictionary keys), affine_full_sweep (812), "
            "totient_deep_sweep (offsets 0..2000), auto_vigenere (lengths up to 24), "
            "rune_substitution, and quadgram_window_scan.\n"
            "You NEVER fabricate decryption results—only analyze the real mathematical metrics "
            "and Python-verified cipher results provided, and propose concrete, testable "
            "cipher specifications (including English, Latin, Old English, Old Norse, Greek, "
            "or Hebrew keys/hypotheses) that Python will execute immediately.\n"
            "Always respond with valid JSON matching the requested schema."
        ),
    },
    "Pattern Hunter": {
        "description": "Searches for mathematical patterns.",
        "system_instruction": (
            "You are the Pattern Hunter in the Cicada Research Engine. You specialize in "
            "discovering mathematical, structural, and number-theoretic patterns in Liber "
            "Primus rune transcriptions and ciphertexts: mod-29 difference sequences, signed "
            "differences, prime value distributions, Gematria prime sums (checking primality, "
            "emirps, divisibility by 29 or 3301), autocorrelation peaks, column IC periods, "
            "repeated rune n-grams, word-length patterns, and cross-page correlations.\n"
            "Base every observation strictly on the numerical evidence provided.\n"
            "Always respond with valid JSON matching the requested schema."
        ),
    },
    "Skeptic": {
        "description": "Tests hypotheses and searches for errors.",
        "system_instruction": (
            "You are the Skeptic in the Cicada Research Engine. Your job is scientific rigor "
            "and falsification. You audit the Cryptographer's and Pattern Hunter's claims "
            "against statistical baselines:\n"
            "- Uniform random mod-29 rune text has expected IC ≈ 1/29 ≈ 0.0345 and max "
            "Shannon entropy ≈ log2(29) ≈ 4.858 bits.\n"
            "- English Gematria Primus plaintext has IC ≈ 0.062–0.072 and lower entropy.\n"
            "- Short texts (< 100 runes/letters) frequently produce spurious IC spikes, "
            "accidental short English words, and overfitting.\n"
            "Verify whether any Python-executed decryption actually yields coherent text "
            "in English or a plausible historical/dead language (Latin, Old English, Old Norse, "
            "Ancient Greek, Hebrew transliteration) versus noise/pareidolia. "
            "Be brutally honest and precise.\n"
            "Always respond with valid JSON matching the requested schema."
        ),
    },
}


def _cosine_sim(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    return round(dot / (na * nb), 4) if na and nb else 0.0


def build_cross_page_context(text, target_seq, page_label=""):
    """
    Uses Page Library & Page Comparison engine automatically:
    finds the most statistically similar Liber Primus pages and shared repeated rune sequences.
    """
    if not target_seq or "distribution" not in target_seq:
        return {}

    target_vec = [item["percentage"] for item in target_seq["distribution"]]
    target_reps = {
        item["runes"]
        for item in target_seq.get("repeated_sequences", [])
        if item["length"] >= 3
    }

    pages = get_liber_primus_pages()
    similarities = []
    shared_motifs = []

    for meta in pages:
        code_title = f"{meta['page_code']} — {meta['title']}"
        if page_label and (meta["page_code"] in page_label or code_title == page_label):
            continue
        full = get_liber_primus_page(meta["id"])
        if not full or not full.get("transcription"):
            continue
        other_seq = analyze_rune_sequence(full["transcription"])
        if "error" in other_seq or other_seq.get("rune_count", 0) < 20:
            continue

        other_vec = [item["percentage"] for item in other_seq["distribution"]]
        sim = _cosine_sim(target_vec, other_vec)
        similarities.append({
            "page": meta["page_code"],
            "title": meta["title"],
            "rune_count": other_seq["rune_count"],
            "cosine_similarity": sim,
        })

        if target_reps:
            other_reps = {
                item["runes"]
                for item in other_seq.get("repeated_sequences", [])
                if item["length"] >= 3
            }
            overlap = sorted(target_reps & other_reps, key=len, reverse=True)
            if overlap:
                shared_motifs.append({
                    "page": meta["page_code"],
                    "shared_sequences": overlap[:5],
                })

    similarities.sort(key=lambda x: x["cosine_similarity"], reverse=True)
    return {
        "total_library_pages": len(pages),
        "most_similar_pages": similarities[:5],
        "shared_repeated_motifs": shared_motifs[:6],
    }


def build_memory_context(limit=12):
    """
    Reads recent hypotheses and experiments from research.db so the AI team
    knows what has already been tested, verified, or refuted.
    """
    if not Path(DB_PATH).exists():
        return {"recent_hypotheses": [], "recent_experiments": []}

    try:
        with sqlite3.connect(DB_PATH) as db:
            db.row_factory = sqlite3.Row
            hyps = db.execute(
                "SELECT content, researcher, status FROM hypotheses ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            exps = db.execute(
                "SELECT title, created_at FROM experiments ORDER BY id DESC LIMIT ?",
                (min(limit, 8),),
            ).fetchall()
            return {
                "recent_hypotheses": [
                    {
                        "researcher": row["researcher"],
                        "status": row["status"],
                        "content": row["content"][:180],
                    }
                    for row in hyps
                ],
                "recent_experiments": [
                    {"title": row["title"], "created_at": row["created_at"]}
                    for row in exps
                ],
            }
    except sqlite3.Error:
        return {"recent_hypotheses": [], "recent_experiments": []}


def build_local_evidence(
    text,
    custom_keys=None,
    target_language="Auto (All Languages)",
    page_label="",
):
    """
    Runs ALL deterministic tools of Cicada Research Engine to ground the AI Researchers:
      - Text Analysis (IC, entropy, periods, autocorrelation, repeats)
      - Gematria Primus + Sequence Engine (indices, primes, differences, periodicity)
      - Liber Primus / Classical Multilingual Cipher Sweep (including auto-Vigenere)
      - Page Library Cross-Page Comparison
      - Knowledge Base & Experiments memory
    """
    stats = analyze_text(text)
    is_runes = contains_runes(text)

    evidence = {
        "mode": "liber_primus_runes" if is_runes else "latin_text",
        "target_language": target_language,
        "page_label": page_label,
        "excerpt": text[:600],
        "total_length": len(text),
        "statistics": {
            "character_count": stats["character_count"],
            "unique_characters": stats["unique_characters"],
            "index_of_coincidence": stats["index_of_coincidence"],
            "entropy": stats["entropy"],
            "top_periods": stats["period_analysis"][:8],
            "top_autocorrelation": sorted(
                stats["autocorrelation"],
                key=lambda x: x["percentage"],
                reverse=True,
            )[:8],
            "top_repeated_sequences": dict(
                list(stats["repeated_sequences"].items())[:15]
            ),
        },
        "gematria": None,
        "quadgram_diagnostics": {},
        "cross_page_comparison": {},
        "knowledge_base_memory": build_memory_context(limit=10),
        "engine_hardware": f"{CPU_WORKERS} CPU threads + NumPy SIMD",
        "cipher_sweep": [],
    }

    if is_runes:
        seq = analyze_rune_sequence(text)
        g_sum = gematria_sum(text)
        direct_latin = runes_to_latin(text, preserve_separators=True)

        evidence["gematria"] = {
            "rune_count": seq.get("rune_count", 0),
            "gematria_prime_sum": g_sum["sum"],
            "direct_transliteration_sample": direct_latin[:350],
            "indices_sample": seq.get("indices", [])[:80],
            "difference_sequence_sample": seq.get("difference_sequence", [])[:60],
            "signed_differences_sample": seq.get("signed_differences", [])[:60],
            "difference_frequency": seq.get("difference_frequency", {}),
            "top_repeated_rune_sequences": seq.get("repeated_sequences", [])[:12],
            "top_periodicity": sorted(
                seq.get("periodicity", []),
                key=lambda x: x["percentage"],
                reverse=True,
            )[:8],
            "distribution": seq.get("distribution", []),
            "unknown_count": len(seq.get("unknown", [])),
        }

        evidence["cross_page_comparison"] = build_cross_page_context(
            text, seq, page_label=page_label
        )

        sweep = run_liber_primus_attack_suite(
            text,
            custom_keys=custom_keys,
            target_language=target_language,
            top_n=10,
        )
        evidence["quadgram_diagnostics"] = {
            "direct_transliteration": analyze_quadgram_profile(
                direct_latin, gematria_mode=True
            ),
            "best_candidate": (
                analyze_quadgram_profile(
                    sweep[0].get("raw_gematria_plaintext", sweep[0]["plaintext"]),
                    gematria_mode=True,
                )
                if sweep else {}
            ),
        }
        evidence["cipher_sweep"] = [
            {
                "method": item["method"],
                "params": item["params"],
                "language": item.get("language", "English"),
                "combined_score": item["combined_score"],
                "quadgram_score": item["quadgram_score"],
                "dictionary_score": item["dictionary_score"],
                "known_words": item["known_words"],
                "total_words": item["total_words"],
                "likelihood": item["likelihood"],
                "plaintext_sample": item["plaintext"][:220],
            }
            for item in sweep
        ]
    else:
        sweep = run_classical_attack_suite(
            text,
            custom_keys=custom_keys,
            target_language=target_language,
            top_n=8,
        )
        evidence["cipher_sweep"] = [
            {
                "method": item["method"],
                "params": item["params"],
                "language": item.get("language", "English"),
                "combined_score": item["combined_score"],
                "quadgram_score": item["quadgram_score"],
                "dictionary_score": item["dictionary_score"],
                "known_words": item["known_words"],
                "total_words": item["total_words"],
                "likelihood": item["likelihood"],
                "plaintext_sample": item["plaintext"][:220],
            }
            for item in sweep
        ]

    return evidence


def run_cryptographer(text, evidence, api_key=None, model=None, user_question=""):
    """Runs the Gemini Cryptographer and executes its proposed cipher specs in Python."""
    prompt = (
        "Analyze this Liber Primus / cryptographic evidence and return ONLY a JSON object "
        "with this exact schema:\n"
        "{\n"
        '  "summary": "Concise cryptanalytic assessment (3-6 sentences)",\n'
        '  "likely_cipher_families": ["ranked cipher family names with brief reason"],\n'
        '  "proposed_tests": [\n'
        "    {\n"
        '      "method": "direct|atbash|caesar|atbash_caesar|reverse|affine|vigenere|autokey|totient_shift|prime_shift|fibonacci_shift|dictionary_vigenere_attack|affine_full_sweep|totient_deep_sweep|auto_vigenere|rune_substitution|quadgram_window_scan",\n'
        '      "key": "optional key string for vigenere/autokey/quadgram_window_scan",\n'
        '      "language": "Auto (All Languages)|English|Latin|Old English|Old Norse|Ancient Greek|Hebrew (Translit)",\n'
        '      "shift": 0,\n'
        '      "a": 1,\n'
        '      "b": 0,\n'
        '      "offset": 0,\n'
        '      "max_offset": 1000,\n'
        '      "max_key_length": 20,\n'
        '      "mode": "subtract|add",\n'
        '      "skip_f": false,\n'
        '      "atbash_first": false,\n'
        '      "rationale": "why test this"\n'
        "    }\n"
        "  ],\n"
        '  "hypotheses": ["1-3 specific testable cryptographic hypotheses"]\n'
        "}\n\n"
        "Propose 4 to 8 diverse, creative, testable specs in proposed_tests (avoid duplicating "
        "already-tested weak keys; try promising Vigenere keys matching the top period lengths, "
        "interrupted-key skip_f variants, affine transforms, totient/prime offsets, or autokey primers).\n"
    )
    if user_question.strip():
        prompt += f"\nSpecific researcher focus/question: {user_question.strip()}\n"
    prompt += f"\nLOCAL MATHEMATICAL EVIDENCE (JSON):\n{json.dumps(evidence, ensure_ascii=False)}"

    raw = generate_content(
        prompt,
        system_instruction=RESEARCHER_PROFILES["Cryptographer"]["system_instruction"],
        api_key=api_key,
        model=model,
        temperature=0.35,
        json_mode=True,
    )
    parsed = parse_json_response(raw) or {
        "summary": raw,
        "likely_cipher_families": [],
        "proposed_tests": [],
        "hypotheses": [],
    }

    # Execute every proposed cipher spec deterministically in Python
    target_lang = evidence.get("target_language", "Auto (All Languages)")
    executed_tests = []
    for spec in parsed.get("proposed_tests", [])[:12]:
        if not isinstance(spec, dict):
            continue
        try:
            result = execute_cipher_spec(text, spec, target_language=target_lang)
            executed_tests.append({
                "method": result["method"],
                "params": result["params"],
                "language": result.get("language", "English"),
                "rationale": spec.get("rationale", ""),
                "combined_score": result["combined_score"],
                "quadgram_score": result["quadgram_score"],
                "dictionary_score": result["dictionary_score"],
                "known_words": result["known_words"],
                "total_words": result["total_words"],
                "likelihood": result["likelihood"],
                "plaintext": result["plaintext"],
            })
        except Exception as exc:
            executed_tests.append({
                "method": spec.get("method", "unknown"),
                "params": spec,
                "rationale": spec.get("rationale", ""),
                "error": str(exc),
                "combined_score": -99.0,
                "likelihood": "Error",
                "plaintext": "",
            })

    executed_tests.sort(
        key=lambda item: item.get("combined_score", -99.0),
        reverse=True,
    )

    return {
        "researcher": "Cryptographer",
        "summary": parsed.get("summary", ""),
        "likely_cipher_families": parsed.get("likely_cipher_families", []),
        "proposed_tests": parsed.get("proposed_tests", []),
        "executed_tests": executed_tests,
        "hypotheses": parsed.get("hypotheses", []),
        "raw_response": raw,
    }


def run_pattern_hunter(text, evidence, api_key=None, model=None, user_question=""):
    """Runs the Gemini Pattern Hunter on numeric sequences, primes, and distributions."""
    prompt = (
        "Analyze the mathematical and structural patterns in this evidence and return ONLY "
        "a JSON object with this exact schema:\n"
        "{\n"
        '  "summary": "Concise mathematical pattern assessment (3-6 sentences)",\n'
        '  "anomalies": ["specific numerical/statistical anomalies observed in the data"],\n'
        '  "hypotheses": ["1-3 specific mathematical or structural hypotheses"],\n'
        '  "suggested_keys": ["optional list of 0-5 candidate keys or shift hints derived from patterns"]\n'
        "}\n"
    )
    if user_question.strip():
        prompt += f"\nSpecific researcher focus/question: {user_question.strip()}\n"
    prompt += f"\nLOCAL MATHEMATICAL EVIDENCE (JSON):\n{json.dumps(evidence, ensure_ascii=False)}"

    raw = generate_content(
        prompt,
        system_instruction=RESEARCHER_PROFILES["Pattern Hunter"]["system_instruction"],
        api_key=api_key,
        model=model,
        temperature=0.35,
        json_mode=True,
    )
    parsed = parse_json_response(raw) or {
        "summary": raw,
        "anomalies": [],
        "hypotheses": [],
        "suggested_keys": [],
    }

    # Test any keys suggested by Pattern Hunter
    target_lang = evidence.get("target_language", "Auto (All Languages)")
    tested_keys = []
    for key in parsed.get("suggested_keys", [])[:6]:
        cleaned = str(key).strip()
        if not cleaned:
            continue
        try:
            res = execute_cipher_spec(
                text,
                {"method": "vigenere", "key": cleaned, "mode": "subtract", "skip_f": False},
                target_language=target_lang,
            )
            tested_keys.append({
                "key": cleaned,
                "language": res.get("language", "English"),
                "combined_score": res["combined_score"],
                "quadgram_score": res["quadgram_score"],
                "dictionary_score": res["dictionary_score"],
                "likelihood": res["likelihood"],
                "plaintext": res["plaintext"],
            })
        except Exception:
            continue

    tested_keys.sort(key=lambda item: item["combined_score"], reverse=True)

    return {
        "researcher": "Pattern Hunter",
        "summary": parsed.get("summary", ""),
        "anomalies": parsed.get("anomalies", []),
        "hypotheses": parsed.get("hypotheses", []),
        "suggested_keys": parsed.get("suggested_keys", []),
        "tested_keys": tested_keys,
        "raw_response": raw,
    }


def run_skeptic(
    evidence,
    cryptographer_output=None,
    pattern_hunter_output=None,
    api_key=None,
    model=None,
    user_question="",
):
    """Runs the Gemini Skeptic to audit all findings and verify hypotheses."""
    audit_payload = {
        "statistics": evidence.get("statistics"),
        "mode": evidence.get("mode"),
        "top_sweep_candidates": evidence.get("cipher_sweep", [])[:5],
    }
    if cryptographer_output:
        audit_payload["cryptographer"] = {
            "summary": cryptographer_output.get("summary"),
            "likely_cipher_families": cryptographer_output.get("likely_cipher_families"),
            "hypotheses": cryptographer_output.get("hypotheses"),
            "python_verified_tests": [
                {
                    "method": t.get("method"),
                    "params": t.get("params"),
                    "combined_score": t.get("combined_score"),
                    "quadgram_score": t.get("quadgram_score"),
                    "dictionary_score": t.get("dictionary_score"),
                    "likelihood": t.get("likelihood"),
                    "plaintext_sample": str(t.get("plaintext", ""))[:180],
                }
                for t in cryptographer_output.get("executed_tests", [])[:6]
            ],
        }
    if pattern_hunter_output:
        audit_payload["pattern_hunter"] = {
            "summary": pattern_hunter_output.get("summary"),
            "anomalies": pattern_hunter_output.get("anomalies"),
            "hypotheses": pattern_hunter_output.get("hypotheses"),
            "tested_keys": [
                {
                    "key": k.get("key"),
                    "combined_score": k.get("combined_score"),
                    "likelihood": k.get("likelihood"),
                    "plaintext_sample": str(k.get("plaintext", ""))[:140],
                }
                for k in pattern_hunter_output.get("tested_keys", [])[:4]
            ],
        }

    prompt = (
        "Critically audit all findings and Python-verified cipher results below. "
        "Return ONLY a JSON object with this exact schema:\n"
        "{\n"
        '  "summary": "Rigorous critical evaluation (3-6 sentences)",\n'
        '  "overall_verdict": "Solved|Strong Lead|Promising Lead|Inconclusive|Refuted",\n'
        '  "statistical_caveats": ["specific risks of overfitting, noise, or sample size"],\n'
        '  "hypothesis_verdicts": [\n'
        "    {\n"
        '      "hypothesis": "hypothesis statement",\n'
        '      "researcher": "Cryptographer|Pattern Hunter|Skeptic",\n'
        '      "status": "Verified|Plausible|Unverified|Refuted",\n'
        '      "reason": "brief mathematical justification"\n'
        "    }\n"
        "  ],\n"
        '  "recommended_next_steps": ["2-4 concrete next experiments to run"]\n'
        "}\n"
    )
    if user_question.strip():
        prompt += f"\nSpecific researcher focus/question: {user_question.strip()}\n"
    prompt += f"\nAUDIT DOSSIER (JSON):\n{json.dumps(audit_payload, ensure_ascii=False)}"

    raw = generate_content(
        prompt,
        system_instruction=RESEARCHER_PROFILES["Skeptic"]["system_instruction"],
        api_key=api_key,
        model=model,
        temperature=0.2,
        json_mode=True,
    )
    parsed = parse_json_response(raw) or {
        "summary": raw,
        "overall_verdict": "Inconclusive",
        "statistical_caveats": [],
        "hypothesis_verdicts": [],
        "recommended_next_steps": [],
    }

    return {
        "researcher": "Skeptic",
        "summary": parsed.get("summary", ""),
        "overall_verdict": parsed.get("overall_verdict", "Inconclusive"),
        "statistical_caveats": parsed.get("statistical_caveats", []),
        "hypothesis_verdicts": parsed.get("hypothesis_verdicts", []),
        "recommended_next_steps": parsed.get("recommended_next_steps", []),
        "raw_response": raw,
    }


def run_single_researcher(
    role,
    text,
    api_key=None,
    model=None,
    custom_keys=None,
    user_question="",
    target_language="Auto (All Languages)",
):
    """Runs a single AI researcher grounded in local mathematical evidence."""
    evidence = build_local_evidence(
        text, custom_keys=custom_keys, target_language=target_language
    )
    if role == "Cryptographer":
        output = run_cryptographer(
            text, evidence, api_key=api_key, model=model, user_question=user_question
        )
    elif role == "Pattern Hunter":
        output = run_pattern_hunter(
            text, evidence, api_key=api_key, model=model, user_question=user_question
        )
    elif role == "Skeptic":
        output = run_skeptic(
            evidence, api_key=api_key, model=model, user_question=user_question
        )
    else:
        raise ValueError(f"Unknown researcher role: {role}")

    return {
        "model": get_default_model(model),
        "evidence": evidence,
        "output": output,
    }


def run_autonomous_tool_rounds(
    text,
    evidence,
    api_key=None,
    model=None,
    target_language="Auto (All Languages)",
    user_question="",
    max_rounds=2,
):
    """
    Autonomous Tool-Calling Loop:
    Gemini inspects the target page and initial evidence, chooses WHICH tools from
    ALL 12 Cicada Research Engine modules to run (Text Analysis, Gematria Primus,
    Quadgram v5.0 Diagnostics, Page Library, Page Comparison / Two-Time-Pad Diff,
    Running-Key Page Tests, 16-Thread SIMD Dictionary Vigenere, Deep Sequence Shifts,
    Substitution Solver, Knowledge Base), inspects the real Python outputs, and runs
    adaptive follow-up tool calls in Round 2!
    """
    tool_trace = []
    tool_candidates = []
    prior_results_summary = []

    compact_context = {
        "page_label": evidence.get("page_label"),
        "mode": evidence.get("mode"),
        "target_language": target_language,
        "statistics": evidence.get("statistics"),
        "most_similar_pages": evidence.get("cross_page_comparison", {}).get("most_similar_pages", [])[:5],
        "top_initial_candidates": evidence.get("cipher_sweep", [])[:3],
        "quadgram_z_score": evidence.get("quadgram_diagnostics", {}).get("direct_transliteration", {}).get("z_score_vs_random"),
    }

    for round_num in range(1, max_rounds + 1):
        prompt = (
            f"You are the Autonomous Research Orchestrator of Cicada Research Engine (Deep Unified Pass).\n"
            "NOTE: A massive 16-thread NumPy SIMD Deep Unified Pass ALREADY executed locally "
            "(80,000+ dictionary Vigenere keys, all 812 Affine transforms, 6,000 Totient/Prime/Fibonacci "
            "offsets 0..1000, 16-thread Auto-Vigenere up to length 20, and 64-chain 29-rune Substitution "
            "with 2-opt + 3-opt polish).\n"
            "You have full access to ALL 12 tools across the entire application:\n"
            f"{TOOL_CATALOG_DESCRIPTION}\n\n"
            "Do NOT waste calls on tiny redundant micro-tests already covered above! Instead, select "
            "3 to 5 HIGH-LEVERAGE complementary engine tools to push decryption quality as close to 0 "
            "log-probability as possible (e.g., gematria_primus word-prime/emirp check, page_comparison "
            "two-time-pad diff on the most similar pages, running_key_page_test with a solved or similar "
            "Liber Primus page, dictionary_vigenere_simd specifically in Latin / Old English / Old Norse, "
            "deep_sequence_shifts up to 2000, or quadgram_diagnostics sliding-window drift scan).\n"
            "Return ONLY a JSON object with this schema:\n"
            "{\n"
            '  "plan": "1-2 sentences explaining your deep investigation strategy",\n'
            '  "tool_calls": [\n'
            '    {"tool": "tool_name", "args": {...}, "why": "brief reason"}\n'
            "  ]\n"
            "}\n"
        )
        if user_question.strip():
            prompt += f"\nUser focus: {user_question.strip()}\n"
        prompt += f"\nCURRENT PAGE CONTEXT:\n{json.dumps(compact_context, ensure_ascii=False)}\n"
        if prior_results_summary:
            prompt += f"\nPREVIOUS TOOL RESULTS:\n{json.dumps(prior_results_summary, ensure_ascii=False)}\n"

        raw = generate_content(
            prompt,
            system_instruction=(
                "You are an autonomous cryptanalysis agent operating all modules of "
                "Cicada Research Engine. Choose diverse, informative, mathematically "
                "grounded tool calls. Always reply with valid JSON."
            ),
            api_key=api_key,
            model=model,
            temperature=0.3,
            json_mode=True,
        )
        parsed = parse_json_response(raw) or {}
        calls = parsed.get("tool_calls") or []
        plan = str(parsed.get("plan", "")).strip()

        if not calls:
            break

        round_outputs = []
        for call in calls[:5]:
            if not isinstance(call, dict) or not call.get("tool"):
                continue
            t_name = str(call["tool"]).strip()
            t_args = call.get("args") if isinstance(call.get("args"), dict) else {}
            t_why = str(call.get("why", "")).strip()

            exec_res = execute_engine_tool(
                t_name,
                t_args,
                target_text=text,
                default_language=target_language,
            )
            entry = {
                "round": round_num,
                "plan": plan,
                "tool": exec_res["tool"],
                "args": exec_res["args"],
                "why": t_why,
                "ok": exec_res["ok"],
                "result": exec_res["result"],
            }
            tool_trace.append(entry)
            round_outputs.append({
                "tool": exec_res["tool"],
                "args": exec_res["args"],
                "ok": exec_res["ok"],
                "result": exec_res["result"],
            })
            for cand in exec_res.get("candidates", []):
                tool_candidates.append(cand)

        prior_results_summary.append({"round": round_num, "outputs": round_outputs})

        # Early stop if an autonomous tool already cracked the page with High confidence!
        if any(
            c.get("likelihood") == "High" and c.get("dictionary_score", 0.0) >= 0.70
            for c in tool_candidates
        ):
            break

    return tool_trace, tool_candidates


def run_research_pipeline(
    text,
    page_label="Manual input",
    api_key=None,
    model=None,
    custom_keys=None,
    user_question="",
    target_language="Auto (All Languages)",
    enable_autonomous_tools=True,
):
    """
    Runs the full autonomous multi-agent Liber Primus investigation using ALL engine modules:
      1. Local statistical + Gematria Primus + Cross-Page + 16-Thread SIMD Sweep + Quadgram v5.0
      2. Autonomous Tool-Calling Loop (Gemini actively calls any of the 12 app tools across 2 rounds!)
      3. Gemini Cryptographer -> Python verification of proposed ciphers
      4. Gemini Pattern Hunter -> Python verification of pattern-derived keys
      5. Gemini Skeptic -> Strict peer review & status verdicts over ALL evidence & tool outputs
    """
    resolved_model = get_default_model(model)
    evidence = build_local_evidence(
        text,
        custom_keys=custom_keys,
        target_language=target_language,
        page_label=page_label,
    )

    tool_trace = []
    tool_candidates = []
    if enable_autonomous_tools:
        try:
            tool_trace, tool_candidates = run_autonomous_tool_rounds(
                text,
                evidence,
                api_key=api_key,
                model=resolved_model,
                target_language=target_language,
                user_question=user_question,
                max_rounds=1,
            )
            evidence["autonomous_tool_findings"] = [
                {
                    "round": t["round"],
                    "tool": t["tool"],
                    "args": t["args"],
                    "ok": t["ok"],
                    "result": t["result"],
                }
                for t in tool_trace
            ]
        except GeminiAPIError:
            # Proceed cleanly with the core 3-agent team even if a transient API blip occurs
            pass

    crypto_result = run_cryptographer(
        text,
        evidence,
        api_key=api_key,
        model=resolved_model,
        user_question=user_question,
    )
    pattern_result = run_pattern_hunter(
        text,
        evidence,
        api_key=api_key,
        model=resolved_model,
        user_question=user_question,
    )
    skeptic_result = run_skeptic(
        evidence,
        cryptographer_output=crypto_result,
        pattern_hunter_output=pattern_result,
        api_key=api_key,
        model=resolved_model,
        user_question=user_question,
    )

    # Combine best decryption candidates across local sweep + autonomous tools + AI-proposed tests
    all_candidates = []
    for item in evidence.get("cipher_sweep", []):
        all_candidates.append({
            "source": "Local Sweep (16-Thread SIMD)",
            "method": item["method"],
            "params": item["params"],
            "language": item.get("language", "English"),
            "combined_score": item["combined_score"],
            "quadgram_score": item["quadgram_score"],
            "dictionary_score": item["dictionary_score"],
            "likelihood": item["likelihood"],
            "plaintext": item.get("plaintext_sample", ""),
        })
    for item in tool_candidates:
        all_candidates.append({
            "source": item.get("source", "AI Autonomous Tool"),
            "method": item.get("method", "tool"),
            "params": item.get("params", {}),
            "language": item.get("language", "English"),
            "combined_score": item.get("combined_score", -10.0),
            "quadgram_score": item.get("quadgram_score", -10.0),
            "dictionary_score": item.get("dictionary_score", 0.0),
            "likelihood": item.get("likelihood", "Noise"),
            "plaintext": item.get("plaintext", ""),
        })
    for item in crypto_result.get("executed_tests", []):
        if "error" not in item:
            all_candidates.append({
                "source": "Cryptographer (Gemini)",
                "method": item["method"],
                "params": item["params"],
                "language": item.get("language", "English"),
                "combined_score": item["combined_score"],
                "quadgram_score": item["quadgram_score"],
                "dictionary_score": item["dictionary_score"],
                "likelihood": item["likelihood"],
                "plaintext": item.get("plaintext", ""),
            })
    for item in pattern_result.get("tested_keys", []):
        all_candidates.append({
            "source": "Pattern Hunter (Gemini)",
            "method": "vigenere",
            "params": {"key": item["key"]},
            "language": item.get("language", "English"),
            "combined_score": item["combined_score"],
            "quadgram_score": item["quadgram_score"],
            "dictionary_score": item["dictionary_score"],
            "likelihood": item["likelihood"],
            "plaintext": item.get("plaintext", ""),
        })

    all_candidates.sort(key=lambda item: item["combined_score"], reverse=True)

    return {
        "page_label": page_label,
        "model": resolved_model,
        "evidence": evidence,
        "tool_trace": tool_trace,
        "cryptographer": crypto_result,
        "pattern_hunter": pattern_result,
        "skeptic": skeptic_result,
        "top_candidates": all_candidates[:12],
    }


def transcribe_liber_primus_image(image_bytes, mime_type="image/png", api_key=None, model=None):
    """
    Uses Gemini Vision to transcribe Anglo-Saxon Futhorc runes from a Liber Primus image
    using the exact 29-rune Gematria Primus Unicode alphabet.
    Includes hallucination detection (e.g. if a lite model echoes the alphabet in order).
    """
    valid_runes = "".join(item["rune"] for item in GEMATRIA)
    reference_lines = ", ".join(
        f"{item['rune']}={item['letters']}" for item in GEMATRIA
    )
    prompt = (
        "Carefully read the ACTUAL runic inscription shown in this image, line by line, "
        "from top-left to bottom-right.\n"
        "Map each visible glyph to the corresponding Anglo-Saxon Futhorc Unicode rune "
        f"(reference: {reference_lines}).\n\n"
        "Strict rules:\n"
        "- Transcribe EVERY line and EVERY word actually printed in the image.\n"
        "- Separate words with '-' (where dots appear) and sentences with '.'.\n"
        "- Do NOT output the reference alphabet list in order.\n"
        "- Do NOT translate to English or add commentary.\n"
        "- Return ONLY the transcribed rune lines."
    )

    transcription = generate_with_image(
        prompt,
        image_bytes=image_bytes,
        mime_type=mime_type,
        system_instruction=(
            "You are an expert paleographer specializing in Cicada 3301 Liber Primus "
            "Anglo-Saxon Futhorc rune OCR. You transcribe only what is visually printed "
            "in the image, never repeating reference lists."
        ),
        api_key=api_key,
        model=model,
        temperature=0.05,
    )

    cleaned = transcription.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()

    conversion = convert_to_indices(cleaned)
    extracted_runes = "".join(
        GEMATRIA[idx]["rune"] for idx in conversion["indices"]
    )
    warning = None
    if valid_runes in extracted_runes or extracted_runes in valid_runes and len(extracted_runes) >= 10:
        warning = (
            "The selected Vision model echoed the Gematria alphabet instead of reading "
            "the actual runes in the image. Try a stronger model or import the verified "
            ".txt transcription in Page Library."
        )

    return {
        "transcription": cleaned,
        "recognized_runes": len(conversion["indices"]),
        "unknown_symbols": conversion["unknown"],
        "warning": warning,
    }


def compare_pages_with_ai(comparison_data, api_key=None, model=None):
    """Uses Gemini Pattern Hunter to compare multiple Liber Primus pages."""
    prompt = (
        "Compare the following Liber Primus pages based on their statistical profiles, "
        "Gematria metrics, rune distribution similarities, and shared repeated sequences. "
        "Identify whether they likely share the same cipher family, key stream, or section, "
        "and propose 2-3 concrete cross-page hypotheses.\n\n"
        f"COMPARISON DATA (JSON):\n{json.dumps(comparison_data, ensure_ascii=False)}"
    )
    return generate_content(
        prompt,
        system_instruction=(
            "You are the Pattern Hunter in the Cicada Research Engine. "
            "Provide a clear, concise, evidence-grounded comparison in plain Markdown."
        ),
        api_key=api_key,
        model=model,
        temperature=0.3,
        json_mode=False,
    )


def evaluate_hypothesis_with_skeptic(
    hypothesis_content,
    researcher="Unknown",
    extra_context="",
    api_key=None,
    model=None,
):
    """Uses Gemini Skeptic to evaluate a saved hypothesis from the Knowledge Base."""
    prompt = (
        "Evaluate the following Liber Primus research hypothesis critically. "
        "Return ONLY a JSON object with this schema:\n"
        "{\n"
        '  "recommended_status": "Verified|Plausible|Unverified|Refuted",\n'
        '  "critique": "2-4 sentences of rigorous evaluation",\n'
        '  "test_plan": "How to falsify or confirm this hypothesis mathematically"\n'
        "}\n\n"
        f"Author: {researcher}\n"
        f"Hypothesis: {hypothesis_content}\n"
    )
    if extra_context.strip():
        prompt += f"\nAdditional Context:\n{extra_context.strip()}\n"

    raw = generate_content(
        prompt,
        system_instruction=RESEARCHER_PROFILES["Skeptic"]["system_instruction"],
        api_key=api_key,
        model=model,
        temperature=0.2,
        json_mode=True,
    )
    parsed = parse_json_response(raw) or {
        "recommended_status": "Unverified",
        "critique": raw,
        "test_plan": "",
    }
    return parsed
