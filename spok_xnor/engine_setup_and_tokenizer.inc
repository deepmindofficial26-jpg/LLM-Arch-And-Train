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

// =========================================================
// TOKENIZER (guarded)
// =========================================================
struct Tokenizer {
    std::unordered_map<std::string, int> word2id;
    std::vector<std::string> id2word;
    static constexpr size_t VOCAB_HARD_LIMIT = 500000;  // [MSP2-8]
    static constexpr size_t TOKENIZE_HARD_LIMIT = 4096;

    void add_word(const std::string& w) {
        if (w.empty()) return;                                  // guard kosong
        if (id2word.size() >= VOCAB_HARD_LIMIT) return;         // guard OOM
        if (word2id.find(w) == word2id.end()) {
            word2id[w] = (int)id2word.size();
            id2word.push_back(w);
        }
    }

    void build_from_corpus() {
        word2id.clear(); id2word.clear();
        for (int i = 0; i < NVOCAB; i++) add_word(VOCAB[i]);
        for (int i = 0; i < RAW_CORPUS_SIZE; i++) {
            std::istringstream iss(RAW_CORPUS[i]);
            std::string word;
            while (iss >> word) {
                for (auto& c : word) c = std::tolower((unsigned char)c);
                add_word(word);
            }
        }
    }

    void build_from_sentences(const std::vector<std::vector<std::string>>& sentences) {
        word2id.clear(); id2word.clear();
        add_word(PAD_TOKEN);
        add_word(UNK_TOKEN);
        add_word(EOS_TOKEN);
        for (const auto& s : sentences)
            for (const auto& w : s)
                add_word(w);
    }

    int encode(const std::string& word) const {
        auto it = word2id.find(word);
        return (it != word2id.end()) ? it->second : 1;
    }

    std::string decode(int id) const {
        return (id >= 0 && id < (int)id2word.size()) ? id2word[id] : "<unk>";
    }

    std::vector<int> tokenize(const std::string& text) const {
        std::vector<int> ids;
        ids.reserve(std::min((size_t)64, TOKENIZE_HARD_LIMIT)); // [MSP2-8]
        std::istringstream iss(text);
        std::string word;
        while (iss >> word) {
            if (ids.size() >= TOKENIZE_HARD_LIMIT) break;        // guard panjang
            for (auto& c : word) c = std::tolower((unsigned char)c);
            ids.push_back(encode(word));
        }
        return ids;
    }

    uint32_t hash() const {
        uint32_t h = 2166136261u;
        for (const auto& w : id2word) {
            for (unsigned char c : w) { h ^= c; h *= 16777619u; }
            h ^= (unsigned char)'\n'; h *= 16777619u;
        }
        return h;
    }

    bool save(const char* path) const {
        if (!path) return false;
        std::ofstream f(path);
        if (!f.is_open()) return false;
        f << "{\n  \"version\": 2,\n  \"size\": " << id2word.size() << ",\n  \"words\": {\n";
        for (size_t i = 0; i < id2word.size(); i++) {
            f << "    \"" << id2word[i] << "\": " << i;
            if (i + 1 < id2word.size()) f << ",";
            f << "\n";
        }
        f << "  }\n}\n";
        return true;
    }

    bool parse(const std::string& text, bool canonical_check) {
        word2id.clear(); id2word.clear();
        std::istringstream f(text);
        std::string line; bool in_words = false;
        while (std::getline(f, line)) {
            size_t st = line.find_first_not_of(" \t");
            if (st == std::string::npos) continue;
            line = line.substr(st);
            if (line.find("\"words\"") != std::string::npos) { in_words = true; continue; }
            if (in_words && !line.empty() && line[0] == '"') {
                size_t colon = line.find(':');
                if (colon != std::string::npos && colon >= 2) {
                    std::string word = line.substr(1, colon - 2);
                    int id = -1;
                    try { id = std::stoi(line.substr(colon + 1)); } // [MSP2-8] try/catch
                    catch (...) { word2id.clear(); id2word.clear(); return false; }
                    if (id < 0 || (size_t)id > VOCAB_HARD_LIMIT) {     // guard besar
                        word2id.clear(); id2word.clear(); return false;
                    }
                    word2id[word] = id;
                    if (id >= (int)id2word.size()) id2word.resize(id + 1);
                    id2word[id] = word;
                }
            }
            if (!line.empty() && line[0] == '}' && in_words) break;
        }
        if (id2word.empty()) return false;
        if (word2id.find(EOS_TOKEN) == word2id.end()) {
            word2id.clear(); id2word.clear(); return false;
        }
        if (canonical_check) {
            int check_n = std::min((int)id2word.size(), NVOCAB);
            for (int i = 0; i < check_n; i++) {
                if (id2word[i] != VOCAB[i]) { word2id.clear(); id2word.clear(); return false; }
            }
        } else {
            if (id2word.size() < 3 || id2word[0] != PAD_TOKEN || id2word[1] != UNK_TOKEN) {
                word2id.clear(); id2word.clear(); return false;
            }
        }
        // sanity: tidak boleh ada string kosong di dalam id2word (selain yang sah)
        for (size_t i = 0; i < id2word.size(); i++)
            if (id2word[i].empty() && i >= 3) { word2id.clear(); id2word.clear(); return false; }
        return true;
    }

    bool load(const char* path, bool canonical_check = true) {
        if (!path) return false;
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::stringstream ss; ss << f.rdbuf();
        return parse(ss.str(), canonical_check);
    }

    bool load_memory(const std::string& json) { return parse(json, false); }
};

static Tokenizer g_tokenizer;

