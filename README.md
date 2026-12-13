# Cicada Research Engine

An open-source cryptanalysis laboratory and multi-agent AI research platform built to study **Cicada 3301's *Liber Primus*** (29-rune Anglo-Saxon Futhorc / *Gematria Primus*) and classical ciphers.

Combines a **multi-threaded NumPy SIMD statistical n-gram engine (~190,000 rune texts/sec)**, authentic **Cicada 3301 mod-29 cipher solvers**, **dead & historical language models**, and an autonomous **3-agent Google Gemini API research team** (*Cryptographer*, *Pattern Hunter*, *Skeptic*).

---

## Highlights & Capabilities

### 1. Gematria Primus & Sequence Analysis (`mod 29`)
- Full 29-rune Anglo-Saxon Futhorc mapping (indices `0–28`, primes `2–109`) with Unicode alias normalization (`ᛄ/ᛂ`, `ᛋ/ᛊ`, `ᛝ/ᛜ`, etc.).
- Clean rune-only statistics (Index of Coincidence, Shannon entropy, column period IC, autocorrelation, repeated rune blocks, mod-29 & signed difference sequences, prime sums & emirps).
- Built-in **Page Library** (SQLite with version history, TXT import/export) and **Page Comparison** (cosine distribution similarity, shared repeated rune sequences, and two-time-pad `(A ± B) mod 29` differential alignment).

### 2. High-Speed N-Gram Engine v5.0 (`quadgram_model.py`)
- Cache-resident `float32` NumPy SIMD tables scoring **~190,000 260-rune texts per second**.
- Multi-order **1/2/3/4/5-gram** scoring with Gematria Primus orthographic normalization (`U/V`, `C/K/Q`, `S/Z`, `NG/ING`, `IA/IO`), Cicada domain prose prior, perplexity, Z-score vs. random baseline, and sliding-window hot-spot drift detection.
- **6 Built-in Languages** (with native 29-rune SIMD tables for every language):
  - **English** (with automatic readable English reconstruction from Gematria Primus)
  - **Latin**
  - **Old English (Anglo-Saxon)**
  - **Old Norse**
  - **Ancient Greek** (transliterated)
  - **Biblical Hebrew** (transliterated)
  - **Auto (All Languages)** mode

### 3. Signature Cicada 3301 & Classical Cipher Solvers (`cicada_ciphers.py`, `cipher_engine.py`, `short_text_solver.py`)
- **Dynamic Beam-Search Interrupted-Key (`skip-F`) Solver**: automatically recovers the exact positions of unencrypted `ᚠ` (`F`) interrupters for both Vigenère and Euler Totient `φ(p_k) = p_k - 1` streams — verified on real Liber Primus Page 02 (*Welcome*, key `DIVINITY`, recovering all 6 skipped `F` positions to `Q = -4.14`).
- **16-Thread SIMD Dictionary Vigenère Sweep**: tests **80,000+ English & dead-language dictionary keys** (direct + Atbash) in ~0.4 seconds.
- **Complete Mod-29 Suite**: Direct, Atbash, Reverse, Caesar (`0–28`), all `812` Affine transforms (~11 ms), deep Totient `φ(p_k)` / Prime / Fibonacci / Emirp / Iterated-Totient / Prime-Square / Prime-Gap sweeps, Progressive Caesar (`841` linear drift shifts), Gematria Prime Autokey, Word/Line-Reset keys, Boustrophedon (snake lines), Word-Reverse, Rail-Fence, and Running-Key page tests.
- **Hybrid Monoalphabetic Substitution Solver**: Word-Pattern CSP Beam Search + **64-chain vectorized Parallel-Tempering SIMD Simulated Annealing** + **vectorized 2-opt & 3-opt cycle polish** (solves even 130-character *spaceless* substitution ciphertexts to 99%+ accuracy in ~1.1 s).

### 4. Autonomous 3-Agent Gemini AI Research Team (`ai_researchers.py`, `engine_tools.py`, `gemini_client.py`)
- **Cryptographer**, **Pattern Hunter**, and **Skeptic** connected to **14 executable Python tools** across the entire engine (no fabricated decryptions — every proposed cipher/key is executed and scored deterministically in Python, and audited by *Skeptic* against statistical baselines).
- Supports **Gemini Vision** rune transcription for uploaded page images, modern `AQ.` keys via `x-goog-api-key` header (plus legacy `AIza...` keys), automatic retry/failover on HTTP 503 spikes, and persistent SQLite logging (**Experiments**, **Knowledge Base**, **Research History**).

---

## Example Verified Findings (Unsolved LP2 Corpus & `LP-18`)

Using this engine across all 58 unsolved Liber Primus Part 2 pages (`LP-00..LP-57`, 13,079 adjacent rune pairs):
- **Confirmed Doublet Deficit:** Consecutive identical runes occur only **0.68%** overall (`89 / 13,079`) and **0.39%** on `LP-18` (`1 / 259`, Monte Carlo `p = 0.00040`), compared to the **3.45%** (`1/29`) random baseline — holding **both inside words (`0.63%`) and across word separators (`0.82%`)**.
- **Rune & Position Uniformity:** The 89 doublets appear uniformly across 28/29 runes (`χ² = 27.98, df = 28`) and are non-periodic (`mod 20: χ² = 24.48, df = 19`), mathematically ruling out a pure random One-Time Pad and pointing toward a continuous-stream cipher that structurally suppresses identical consecutive outputs.
- **Falsified on `LP-18`:** Simple single-layer mod-29 ciphers, 80,000+ dictionary Vigenère keys across 6 languages, 812 Affine, 6,000+ Totient/Prime/Fibonacci/Emirp shifts, 206 rectangular matrix/columnar transpositions (`13×20`, `20×13`, spirals, snakes, `w=3..5`), lagged ciphertext-autokey (`lags 1..25`), and full-offset Two-Time-Pad alignments against `LP-16/17/28/40/54`.

---

## Quick Start

### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Optional: A free or paid **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey) (all local cryptanalysis tools work offline without a key).

### Installation

```bash
git clone https://github.com/markmmm-dotcom/-Cicada-Research-Engine.git
cd -Cicada-Research-Engine

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and set your Gemini API key (or enter it directly inside the **AI Researchers** tab in the UI):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### Run

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application (9 research workspaces) |
| `gematria.py` | Gematria Primus 29-rune alphabet, primes, transliteration, aliases |
| `quadgram_model.py` | v5.0 NumPy SIMD 1–5 gram engine + multilingual 29-rune tables + diagnostics |
| `languages.py` | Dead & historical language models (Latin, Old English, Old Norse, Ancient Greek, Hebrew) |
| `cicada_ciphers.py` | Signature Cicada 3301 ciphers (beam skip-F, Emirps, Progressive Caesar, Gematria Autokey, Boustrophedon, Rail-Fence) |
| `cipher_engine.py` | Unified 16-thread SIMD mod-29 & classical cipher suite + 64-chain substitution |
| `short_text_solver.py` | Hybrid Word-Pattern CSP + 64-chain vectorized SA + 2-opt/3-opt solver |
| `analysis_engine.py` | Clean rune/text IC, entropy, frequency, periodicity, autocorrelation |
| `sequence_engine.py` | Mod-29 numerical differences, repeated rune sequences, periodicity |
| `gemini_client.py` | Gemini REST API client (`x-goog-api-key`, Vision, JSON mode, 503 failover) |
| `ai_researchers.py` | 3-agent team (*Cryptographer*, *Pattern Hunter*, *Skeptic*) + autonomous orchestrator |
| `engine_tools.py` | 14-tool registry giving the AI team full access to every app module |
| `research_storage.py` | SQLite persistence for pages, versions, rune analyses, experiments, hypotheses, AI runs |
| `gematria_page.py`, `liber_primus_library.py`, `page_comparison.py` | Dedicated Streamlit workspace views |

---

## Contributing & Open Collaboration

This is a **fully open, public community project**. Researchers, cryptanalysts, developers, and Cicada 3301 enthusiasts from anywhere in the world are welcome to:

- **Fork** the repository and experiment with new cipher hypotheses or AI prompts
- **Improve** the n-gram models, add new languages, or optimize the SIMD solvers
- **Open Pull Requests** with new cryptanalysis tools, bug fixes, or verified findings
- **Share Issues & Discussions** to test ideas on unsolved *Liber Primus* pages together

Feel free to modify, extend, redistribute, or build your own tools on top of this engine — no permission required.

---

## License — Public Domain (No Copyright)

This project is dedicated to the **Public Domain** under [The Unlicense](LICENSE).

There is **no copyright** on this codebase: anyone is free to copy, modify, improve, publish, use, or distribute this software for any purpose, commercial or non-commercial, without restrictions or attribution requirements.
