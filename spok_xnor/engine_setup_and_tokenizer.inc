// =========================================================
// spok_xnor.cpp — XNOR-Transformer Engine v5.1-MSP2
//   Basis : v5.1-MSP1 (Modern Stability & Selectivity Pack)
//   Audit : + Layer Guards Kokoh, RoPE Cache, Top-P Sampling,
//           Perplexity Stats, Per-Layer Selftest.
//   Aturan: SELURUH rumus v5.1-MSP1 dipertahankan apa adanya.
// =========================================================
// [MSP-2] PENAMBAHAN (di atas MSP1)
//   [MSP2-1] GEN_TOP_P (fallback =1.0, legacy greedy)
//   [MSP2-2] GEN_SAMPLE_MODE (fallback =0, legacy greedy)
//   [MSP2-3] spok_set_sampling() runtime override
//   [MSP2-4] Nucleus sampling di spok_generate (hanya aktif jika
//            GEN_SAMPLE_MODE=1 dan GEN_TOP_P<1.0)
//   [MSP2-5] Perplexity murni (CE-only) di training_stats.json
//   [MSP2-6] spok_perplexity() C API
//   [MSP2-7] spok_layer_selftest() untuk validasi per-lapisan
//   [MSP2-8] Guard ketat per lapisan (tokenizer, dataset,
//            RMSNorm, Linear, MHA, FFN, Block, Model,
//            Generation, Serialization)
//   [MSP2-9] RoPE cos/sin cache (percepatan non-inklusif,
//            perilaku identik)
// =========================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cmath>
#include <csignal>      // [CKPT] for SIGINT handler
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <fstream>
#include <sstream>
#include <dirent.h>
#include "../spok_config.h"
#include "../spok_modern.h"

// [MSP2] Catatan: semua konstanta GEN_* di spok_config.h didefinisikan
// sebagai `static constexpr`, BUKAN makro preprocessor. Karena itu
// blok `#ifndef GEN_*` di sini TIDAK BERGUNA (preprocessor tidak
// melihat `static constexpr`) dan justru berisiko bentrok.
// Semua GEN_* wajib ada di spok_config.h — jika tidak, compile error
// adalah sinyal yang benar (bukan fallback diam-diam).
//
// Satu-satunya fallback yang tetap dipertahankan: SPOK_GUARD_VERBOSE,
// karena ia memang makro preprocessor yang boleh absen.
#ifndef SPOK_GUARD_VERBOSE
#define SPOK_GUARD_VERBOSE 1
#endif

#ifdef EMSCRIPTEN
#include <emscripten/emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

// =========================================================
// [MSP2-8] LAYER GUARDS — kokoh, ringan, konsisten
// =========================================================
#define SPOK_GUARD_MSG(tag, msg) \
    do { if (SPOK_GUARD_VERBOSE) fprintf(stderr, "[LAYER-GUARD %s] %s\n", tag, msg); } while (0)

#define SPOK_REQUIRE(cond, tag, msg) \
    do { if (!(cond)) { SPOK_GUARD_MSG(tag, msg); return; } } while (0)

#define SPOK_REQUIRE_RET(cond, tag, msg, ret) \
    do { if (!(cond)) { SPOK_GUARD_MSG(tag, msg); return ret; } } while (0)

static constexpr uint32_t BIN_VERSION_EFFECTIVE =
    (BIN_VERSION >= 10u) ? (uint32_t)BIN_VERSION : 10u;

static std::string g_vocab_buf;
static std::string g_decode_buf;

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline float stable_sigmoid(float x) {
    if (x >= 0.0f) { float z = std::exp(-x); return 1.0f / (1.0f + z); }
    else           { float z = std::exp(x);  return z / (1.0f + z); }
}

static inline bool grad_ok(float g) { return std::isfinite(g) && std::fabs(g) < 1e30f; }
static constexpr float BC_FLOOR = 1e-12f;
static constexpr float MAGNITUDE_LIMIT = 1e6f;

static bool finite_vector(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x) || std::fabs(x) > MAGNITUDE_LIMIT) return false;
    return true;
}


// [CKPT] Ctrl+C flag — signal-safe.
// Dideklarasikan di sini (bukan di checkpoint.inc) karena dipakai oleh
// loss_and_training_helpers.inc, generation.inc, dan training_statistics.inc
// yang di-include LEBIH AWAL daripada checkpoint.inc.
// `sig_atomic_t` tersedia dari <csignal> yang sudah di-include di atas.
static volatile sig_atomic_t g_ctrl_c_pressed = 0;

// =========================================================
// TOKENIZER (guarded)
// =========================================================
// =========================================================
// [BPE-UPGRADE] Byte-level BPE Tokenizer
// =========================================================
// Base vocab (259):
//   0..255   = raw byte values (UTF-8 stream)
//   256      = <pad>
//   257      = <unk>
//   258      = <eos>
// Merged: 259..(259+n_merges)
//
// Encode: UTF-8 bytes → iterative merge of most frequent pairs.
// Decode: token bytes → concat → UTF-8 decode.
//
// Backward compat: interface method (encode/decode/tokenize/hash/save/load)
// sama dengan versi word-level, jadi file lain tidak perlu tahu ini BPE.
struct Tokenizer {
    static constexpr size_t VOCAB_HARD_LIMIT   = 2000000;
    static constexpr size_t TOKENIZE_HARD_LIMIT = 65536;
    static constexpr int    BASE_SPECIAL       = 260;   // +1 for WB
    static constexpr int    PAD_ID             = 256;
    static constexpr int    UNK_ID             = 257;
    static constexpr int    EOS_ID             = 258;
    static constexpr int    WORD_BOUNDARY_ID   = 259;   // NEW: space at word start

    // Merge rules (byte pair → merged_id). merged_id = BASE_SPECIAL + index.
    std::vector<std::pair<int,int>> merges;
    std::vector<std::string>        id2bytes;   // byte sequence per token
    std::unordered_map<uint64_t,int> pair2merged;  // (a<<32|b) -> merged_id

    // For backward compat with code that reads id2word (generation, hash).
    std::unordered_map<std::string,int> word2id;  // unused for BPE, kept for API
    std::vector<std::string>            id2word;  // display strings (for hash only)

    int base_vocab = 0;
    int merged_count = 0;

    void init_base() {
        id2bytes.clear(); id2bytes.reserve(4096);
        for (int i = 0; i < 256; i++) id2bytes.push_back(std::string(1, (char)(unsigned char)i));
        id2bytes.push_back("<pad>");
        id2bytes.push_back("<unk>");
        id2bytes.push_back("<eos>");
        id2bytes.push_back(" ");         // WORD_BOUNDARY_ID represents space
        merges.clear(); pair2merged.clear();
        base_vocab = BASE_SPECIAL;
        merged_count = 0;
        // id2word for hash() compatibility — represent bytes as display strings
        id2word.clear();
        for (int i = 0; i < 256; i++) {
            char buf[8]; snprintf(buf, sizeof(buf), "b%02X", i);
            id2word.push_back(buf);
        }
        id2word.push_back("<pad>");
        id2word.push_back("<unk>");
        id2word.push_back("<eos>");
        id2word.push_back(" ");
    }

    // -------- Training (byte-level BPE) --------
    void train_bpe(const std::vector<std::string>& corpus, int target_vocab,
                   int min_pair_count = BPE_MIN_PAIR_COUNT) {
        init_base();
        if ((int)corpus.size() > BPE_TRAIN_SAMPLES) {
            printf("[BPE] Subsampling corpus %zu → %d for training\n",
                   corpus.size(), BPE_TRAIN_SAMPLES);
        }
        // Convert each line to byte IDs
        std::vector<std::vector<int>> seqs;
        seqs.reserve(std::min((int)corpus.size(), BPE_TRAIN_SAMPLES));
        for (size_t i = 0; i < corpus.size() && (int)seqs.size() < BPE_TRAIN_SAMPLES; i++) {
            const std::string& s = corpus[i];
            std::vector<int> seq;
            seq.reserve(s.size());
            for (unsigned char c : s) {
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
                    seq.push_back(WORD_BOUNDARY_ID);     // [WB-FIX]
                else
                    seq.push_back((int)c);
            }
            if (seq.size() >= 2) seqs.push_back(std::move(seq));
        }
        if (seqs.empty()) { printf("[BPE] ERROR: no valid lines\n"); return; }

        auto t0 = std::chrono::steady_clock::now();
        bool interrupted = false;
        while ((int)id2bytes.size() < target_vocab) {
            // [SIGINT] Responsif: cek flag setiap iterasi merge (≤2 detik delay)
            if (g_ctrl_c_pressed) { interrupted = true; break; }
            // Count pairs
            std::unordered_map<uint64_t,int> counts;
            counts.reserve(1 << 16);
            for (size_t si = 0; si < seqs.size(); si++) {
                if ((si & 1023) == 0 && g_ctrl_c_pressed) { interrupted = true; break; }
                const auto& seq = seqs[si];
                for (size_t i = 0; i + 1 < seq.size(); i++) {
                    uint64_t k = ((uint64_t)(uint32_t)seq[i] << 32) | (uint32_t)seq[i+1];
                    counts[k]++;
                }
            }
            if (interrupted) break;
            // Find best pair
            uint64_t best_key = 0; int best_count = 0;
            for (const auto& kv : counts) if (kv.second > best_count) { best_count = kv.second; best_key = kv.first; }
            if (best_count < min_pair_count) break;
            int a = (int)(best_key >> 32);
            int b = (int)(best_key & 0xFFFFFFFFu);
            int new_id = (int)id2bytes.size();
            merges.push_back({a, b});
            pair2merged[best_key] = new_id;
            std::string bytes = id2bytes[a] + id2bytes[b];
            id2bytes.push_back(bytes);
            id2word.push_back(bytes);   // display string for hash
            // Apply merge in all sequences
            for (auto& seq : seqs) {
                std::vector<int> out; out.reserve(seq.size());
                for (size_t i = 0; i < seq.size(); ) {
                    if (i + 1 < seq.size() && seq[i] == a && seq[i+1] == b) {
                        out.push_back(new_id); i += 2;
                    } else { out.push_back(seq[i]); i++; }
                }
                seq = std::move(out);
            }
            merged_count++;
            if ((merged_count & 255) == 0) {
                auto t1 = std::chrono::steady_clock::now();
                int sec = (int)std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count();
                printf("[BPE] merges=%d vocab=%zu best_pair_count=%d elapsed=%ds\n",
                       merged_count, id2bytes.size(), best_count, sec);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        int sec = (int)std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count();
        if (interrupted) {
            printf("[BPE] INTERRUPTED — vocab=%zu (base=%d + merges=%d) after %ds\n",
                   id2bytes.size(), BASE_SPECIAL, merged_count, sec);
        } else {
            printf("[BPE] Training DONE: vocab=%zu (base=%d + merges=%d) in %ds\n",
                   id2bytes.size(), BASE_SPECIAL, merged_count, sec);
        }
    }

    // -------- Encode: bytes → merges --------
    std::vector<int> encode_bytes(const std::vector<int>& bytes) const {
        std::vector<int> seq = bytes;
        // Iteratively apply merges (naive: scan until no more)
        bool changed = true;
        while (changed) {
            changed = false;
            std::vector<int> out; out.reserve(seq.size());
            for (size_t i = 0; i < seq.size(); ) {
                if (i + 1 < seq.size()) {
                    uint64_t k = ((uint64_t)(uint32_t)seq[i] << 32) | (uint32_t)seq[i+1];
                    auto it = pair2merged.find(k);
                    if (it != pair2merged.end()) {
                        out.push_back(it->second); i += 2; changed = true; continue;
                    }
                }
                out.push_back(seq[i]); i++;
            }
            seq = std::move(out);
        }
        return seq;
    }

    // -------- Legacy API: encode(string) → ids --------
    std::vector<int> tokenize(const std::string& text) const {
        std::vector<int> bytes;
        bytes.reserve(text.size());
        for (unsigned char c : text) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
                bytes.push_back(WORD_BOUNDARY_ID);       // [WB-FIX]
            else
                bytes.push_back((int)c);
        }
        std::vector<int> ids = encode_bytes(bytes);
        if (ids.empty()) ids.push_back(UNK_ID);
        return ids;
    }

    // Legacy single-word encode (used by dataset.inc word-level path, unused in BPE mode)
    int encode(const std::string& word) const {
        auto ids = tokenize(word);
        return ids.empty() ? UNK_ID : ids[0];
    }

    // Legacy per-id decode — returns byte sequence (may be invalid UTF-8 mid-token).
    // For full text, use decode_sequence(ids).
    std::string decode(int id) const {
        if (id >= 0 && id < (int)id2bytes.size()) return id2bytes[id];
        return "";
    }

    // Concat byte sequences then UTF-8 decode (replaces invalid with U+FFFD)
    std::string decode_sequence(const std::vector<int>& ids) const {
        std::string bytes;
        for (int id : ids) {
            if (id == WORD_BOUNDARY_ID) {
                bytes += ' ';                             // [WB-FIX]
            } else if (id >= 0 && id < (int)id2bytes.size()) {
                bytes += id2bytes[id];
            } else {
                bytes += '\xEF'; bytes += '\xBF'; bytes += '\xBD';
            }
        }
        return utf8_clean(bytes);
    }

    static std::string utf8_clean(const std::string& in) {
        std::string out; out.reserve(in.size());
        size_t i = 0;
        while (i < in.size()) {
            unsigned char c = (unsigned char)in[i];
            int len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
            if (i + len > in.size()) { out += "\xEF\xBF\xBD"; break; }
            bool ok = true;
            for (int k = 1; k < len; k++) {
                if (((unsigned char)in[i+k] & 0xC0) != 0x80) { ok = false; break; }
            }
            if (ok) { out.append(in, i, len); i += len; }
            else { out += "\xEF\xBF\xBD"; i++; }
        }
        return out;
    }

    // -------- build_from_corpus / build_from_sentences (training entry) --------
    void build_from_corpus() {
        std::vector<std::string> corpus;
        for (int i = 0; i < RAW_CORPUS_SIZE; i++) corpus.push_back(RAW_CORPUS[i]);
        train_bpe(corpus, BPE_TARGET_VOCAB);
    }

    void build_from_sentences(const std::vector<std::vector<std::string>>& sentences) {
        std::vector<std::string> corpus;
        corpus.reserve(sentences.size());
        for (const auto& s : sentences) {
            std::string line;
            for (const auto& w : s) { if (!line.empty()) line += ' '; line += w; }
            corpus.push_back(line);
        }
        train_bpe(corpus, BPE_TARGET_VOCAB);
    }

    // -------- Hash (for serialization integrity) --------
    uint32_t hash() const {
        uint32_t h = 2166136261u;
        auto mix = [&](uint32_t v) { h ^= v; h *= 16777619u; };
        mix((uint32_t)base_vocab); mix((uint32_t)merged_count);
        for (const auto& m : merges) { mix((uint32_t)m.first); mix((uint32_t)m.second); }
        return h;
    }

    // -------- Save / Load (JSON v3) --------
    bool save(const char* path) const {
        if (!path) return false;
        FILE* f = fopen(path, "w"); if (!f) return false;
        fprintf(f, "{\n  \"version\": 3,\n  \"type\": \"bpe_byte\",\n");
        fprintf(f, "  \"base\": %d,\n  \"merges\": [\n", BASE_SPECIAL);
        for (size_t i = 0; i < merges.size(); i++) {
            fprintf(f, "    [%d,%d]%s\n", merges[i].first, merges[i].second,
                    (i + 1 < merges.size()) ? "," : "");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
        return true;
    }

    bool load(const char* path, bool /*canonical_check*/ = false) {
        if (!path) return false;
        std::ifstream f(path); if (!f.is_open()) return false;
        std::stringstream ss; ss << f.rdbuf();
        return load_memory(ss.str());
    }

    bool load_memory(const std::string& json) {
        init_base();
        // Simple parse: find "merges": [ then read [a,b] pairs
        auto mpos = json.find("\"merges\":");
        if (mpos == std::string::npos) return false;
        mpos = json.find('[', mpos + 10);
        if (mpos == std::string::npos) return false;
        // Skip the outer [
        mpos++;
        while (mpos < json.size()) {
            auto lb = json.find('[', mpos);
            if (lb == std::string::npos) break;
            auto comma = json.find(',', lb);
            auto rb = json.find(']', lb);
            if (comma == std::string::npos || rb == std::string::npos) break;
            int a = std::atoi(json.c_str() + lb + 1);
            int b = std::atoi(json.c_str() + comma + 1);
            if (a < 0 || a >= (int)id2bytes.size()) return false;
            if (b < 0 || b >= (int)id2bytes.size()) return false;
            int new_id = (int)id2bytes.size();
            merges.push_back({a, b});
            pair2merged[((uint64_t)(uint32_t)a << 32) | (uint32_t)b] = new_id;
            std::string bytes = id2bytes[a] + id2bytes[b];
            id2bytes.push_back(bytes);
            id2word.push_back(bytes);
            merged_count++;
            mpos = rb + 1;
            // Stop if outer ] reached
            auto next_nonspace = json.find_first_not_of(" \t\n\r,", mpos);
            if (next_nonspace != std::string::npos && json[next_nonspace] == ']') break;
        }
        printf("[BPE] Loaded vocab: base=%d merges=%d total=%zu\n",
               BASE_SPECIAL, merged_count, id2bytes.size());
        return true;
    }
};

static Tokenizer g_tokenizer;

