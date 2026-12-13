#pragma once
#include <random>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdint>
// =========================================================
// Hyperparameters — XNOR-Transformer Architecture
// v5.0: STABILITY + ARCHITECTURE UPGRADE
//   - LR regime dikalibrasi ulang (2e-3 → 3e-4, warmup 8 → 3)
//   - BIN_VERSION 9 (QK-Norm, LayerScale, SwiGLU, gate)
// v5.1-MSP1: MODERN STABILITY & SELECTIVITY PACK
//   - BIN_VERSION 10 (+forget gate, +head gate, +sink, +token-shift)
//   - Blok MODERN_* di bawah mengambil alih default spok_modern.h
// =========================================================
static constexpr int MAXLEN       = 64;   // [BPE-UPGRADE] 32 → 64 (BPE kompres ~2-3 byte/token)
static constexpr int NCLASSES     = MAXLEN + 1;
static constexpr int DIM          = 256;
static constexpr int NVOCAB       = 83;
static constexpr int N_BLOCKS     = 8;
static constexpr int GQA_HEADS    = 8;    // head_dim = 64/4 = 16 (Genap untuk RoPE)
// [MOE] MOE_EXPERTS dipindah ke blok MOE CONFIG di bawah (line 77+).
// Dihapus dari sini untuk menghindari redefinition.
// static constexpr int MOE_EXPERTS  = 4;
static constexpr int FFN_DIM      = 1024;
static constexpr float CONFIDENCE_THRESHOLD = 0.35f;
static constexpr bool  ENABLE_VERIFICATION  = true;
// Training Hyperparameters (STABIL — v5.0)
static constexpr float LR_INITIAL      = 3e-4f;   // v5.0: was 2e-3 (4× lebih kecil)
static constexpr float GRAD_CLIP       = 1.0f;
static constexpr float RMSNORM_EPS     = 1e-5f;
static constexpr float DROPOUT_RATE    = 0.15f;
// [OBS/DROPOUT] aktifkan saat training skala besar; false = off (default).
// Bila false: DROPOUT_RATE diabaikan (tidak ada mask generation).
// Bila true: inverted dropout di residual path block (attn + ffn).
static constexpr bool  DROPOUT_ENABLE  = true;
static constexpr float LABEL_SMOOTHING = 0.15f;
static constexpr float WEIGHT_DECAY    = 1e-2f;
static constexpr float RESIDUAL_SCALE  = 0.1f;
// [REMOVED] TRAINING_EPOCHS — dead constant (tidak dipakai di manapun);
//           yang aktif adalah MAX_TRAIN_EPOCHS di bawah
// Stabilizer
static constexpr float WEIGHT_CLIP     = 5.0f;
static constexpr float MOMENTUM_CLIP   = 2.0f;
static constexpr float GAMMA_MIN       = 0.2f;
static constexpr float GAMMA_MAX       = 5.0f;
static constexpr int   WARMUP_EPOCHS   = 3;       // v5.0: was 8
static constexpr float LR_WARM_START   = 5e-5f;   // v5.0: was 1e-4
// AdamW
static constexpr float ADAM_BETA1 = 0.9f;
static constexpr float ADAM_BETA2 = 0.999f;
static constexpr float ADAM_EPS   = 1e-8f;
// Structure-aware auxiliary role head
static constexpr float ROLE_LOSS_WEIGHT = 0.1f;
// Cosine LR + warm restart
static constexpr float LR_COSINE_MIN     = 3e-5f;   // v5.0: was 1e-4
static constexpr float LR_RESTART_FACTOR = 0.5f;
static constexpr float LR_RESTART_FLOOR  = 0.125f;
// Accuracy-Driven Training
// [1M-UPGRADE] Tuned for 1M dataset on 2 vCPU Colab (~4 jam/epoch).
static constexpr float TARGET_ACCURACY      = 0.85f;
static constexpr int   MAX_TRAIN_EPOCHS     = 10;
static constexpr int   EVAL_INTERVAL        = 10;
static constexpr int   PATIENCE             = 3;

// [BPE-UPGRADE] Byte-level BPE tokenizer (migrasi dari word-level).
// BIN_VERSION wajib naik: .bin lama tidak kompatibel (vocab hash beda).
static constexpr int  BPE_TARGET_VOCAB     = 4096;    // vocab akhir (259 base + merges)
static constexpr int  BPE_TRAIN_SAMPLES    = 100000;  // subsample untuk training BPE (speed)
static constexpr int  BPE_MIN_PAIR_COUNT   = 3;       // stop kalau best pair < 3
// [REMOVED] USE_BPE_TOKENIZER — dead flag (tidak ada cabang kode yang baca ini);
//           tokenizer selalu BPE. Kalau perlu word-level fallback nanti,
//           implementasikan sebagai cabang di Tokenizer::build_from_sentences.

// [1M-UPGRADE] Sampling for large datasets. 0 = disabled (full dataset).
// Untuk verifikasi MoE+token-shift: 5K/10K. Untuk training serius: 30K/50K.
static constexpr int EVAL_SAMPLE_SIZE       = 200;   // 2000 → 200 (10× lebih cepat untuk dataset kecil)
static constexpr int TRAIN_SAMPLE_PER_EPOCH = 5000;    // sample train (shuffle-based)
static constexpr int WRONG_SCAN_THRESHOLD   = 100000;  // skip wrong scan if n > this

// [CKPT-AUTO] Auto-save interval in seconds. 0 = disabled.
// Every N seconds during training (not per epoch), write .bin + ckpt.json.
// Colab 12h session: 900s (15 min) → ~48 saves per session, safe.
static constexpr int AUTO_SAVE_INTERVAL_SEC = 900;

static constexpr uint32_t BIN_MAGIC   = 0x53504F4B;
static constexpr uint32_t BIN_VERSION = 12;  // v5.3: byte-level BPE tokenizer (wajib retrain)
static const char* BIN_PATH   = "spok_weights.bin";
static const char* VOCAB_PATH = "vocab.json";
// LayerScale
static constexpr float LAYERSCALE_INIT = 0.1f;
// =========================================================
// MOE CONFIG (v5.2) — Top-K Router + SwiGLU Experts
// ---------------------------------------------------------
// Default MOE_ENABLE=false: arsitektur dense (backward compatible
// penuh dengan BIN v11). Set true: BIN berubah ke v12 (retrain wajib).
// =========================================================
static constexpr bool  MOE_ENABLE            = true;  // master switch
static constexpr int   MOE_EXPERTS           = 4;      // N expert (per block)
static constexpr int   MOE_TOP_K             = 2;      // 1=Switch, 2=GShard (future)
static constexpr float MOE_LOAD_BALANCE_WEIGHT = 0.01f; // alpha LB loss
static constexpr float MOE_ROUTER_INIT_STD   = 0.02f;  // router W std init

// Anomaly detection thresholds (aktif hanya jika MOE_ENABLE=true)
static constexpr float MOE_ANOMALY_LOSS_SPIKE_FACTOR   = 2.0f;  // loss > 2× baseline → warn
static constexpr float MOE_ANOMALY_ACC_DROP_THRESHOLD  = 0.10f; // acc < baseline-10% → warn
static constexpr float MOE_ANOMALY_ROUTER_COLLAPSE_MAX = 0.90f; // 1 expert >90% → collapse
static constexpr float MOE_ANOMALY_DEAD_EXPERT_MIN     = 0.01f; // 1 expert <1% → dead

// Guard compile-time
static_assert(MOE_EXPERTS >= 2, "MOE_EXPERTS harus >= 2");
static_assert(MOE_TOP_K >= 1 && MOE_TOP_K <= MOE_EXPERTS,
              "MOE_TOP_K harus 1..MOE_EXPERTS");
// =========================================================
// BARU v5.1-MSP1 — MODERN STABILITY & SELECTIVITY PACK
// ---------------------------------------------------------
// PENTING: macro SPOK_MODERN_CUSTOM_CONFIG memberi tahu
// spok_modern.h agar TIDAK memakai default internalnya dan
// memakai SELURUH konstanta di blok ini. Blok ini wajib
// dibiarkan UTUH: jika satu saja hilang, kompilasi gagal
// (itu disengaja sebagai pengaman, bukan bug).
//
// Letak: setelah LAYERSCALE_INIT, sebelum REMOTE STOP.
// Semua nilai di bawah = default yang sudah lolos selftest
// gradien finite-difference (modern::selftest).
//
// Rollback total: set MODERN_ENABLE = false -> perilaku
// identik v5.0 (ALiBi statis, hard clamp ±60, tanpa
// sink/gate/cap/z-loss). Layout biner tetap sama.
// =========================================================
#define SPOK_MODERN_CUSTOM_CONFIG
// --- Saklar utama & per fitur ----------------------------
static constexpr bool  MODERN_ENABLE            = true;   // false = parity v5.0 persis
static constexpr bool  MODERN_ENABLE_FORGET     = true;   // M3 FoX decay (pengganti ALiBi)
static constexpr bool  MODERN_ENABLE_SINK       = true;   // M2 learnable sink logit
static constexpr bool  MODERN_ENABLE_HEADGATE   = true;   // M4 gated attention
static constexpr bool  MODERN_ENABLE_LOGITGUARD = true;   // M5 final cap + z-loss
static constexpr bool  MODERN_ENABLE_TOKENSHIFT = true;  // M7 opsional (RWKV time-mix)
// --- Batas numerik ---------------------------------------
static constexpr float MODERN_ATTN_LOGIT_CAP    = 30.0f;  // M1 |cap(raw)| < 30
static constexpr float MODERN_DECAY_MAX         = 30.0f;  // M3 D_ij >= -30
static constexpr float MODERN_FORGET_Z_CLAMP    = 12.0f;  // M3 |z_f| <= 12
static constexpr float MODERN_SINK_CLAMP        = 12.0f;  // M2 |lambda| <= 12
static constexpr float MODERN_FINAL_LOGIT_CAP   = 20.0f;  // M5 |z_final| < 20
static constexpr float MODERN_ZLOSS_WEIGHT      = 1e-4f;  // M5 lambda_z
// --- Inisialisasi (identity-at-init) ---------------------
static constexpr float MODERN_GATE_SCALE        = 2.0f;   // g=2*sigmoid(z) -> 1.0 di init
static constexpr float MODERN_SINK_INIT         = -3.0f;  // massa sink awal < 5%
static constexpr float MODERN_SHIFT_INIT        = 0.90f;  // mu awal token-shift
static constexpr int   MODERN_SINK_TOKENS       = 2;      // WAJIB = sink_size dataset (=2)
// --- Optimizer modul baru (Cautious Adam-atan2-W) --------
static constexpr float MODERN_ATAN2_SCALE       = 1.0f;   // |update| <= pi
static constexpr float MODERN_UPDATE_CLIP       = 4.0f;   // pengaman, praktis inert
static constexpr float MODERN_WEIGHT_CLIP       = 5.0f;   // selaras WEIGHT_CLIP
static constexpr float MODERN_WD                = 1e-4f;  // decoupled, bobot saja
static constexpr bool  MODERN_CAUTIOUS          = true;   // masking searah gradien
// --- Tag layout biner ------------------------------------
// Tag diturunkan dari kombinasi flag: mengubah flag fitur
// otomatis menolak .bin lama (mencegah bobot terlatih pada
// konfigurasi fitur berbeda dipakai secara diam-diam).
static constexpr uint32_t MODERN_FEATURE_FLAGS =
      (MODERN_ENABLE            ? 0x01u : 0u)
    | (MODERN_ENABLE_FORGET     ? 0x02u : 0u)
    | (MODERN_ENABLE_SINK       ? 0x04u : 0u)
    | (MODERN_ENABLE_HEADGATE   ? 0x08u : 0u)
    | (MODERN_ENABLE_LOGITGUARD ? 0x10u : 0u)
    | (MODERN_ENABLE_TOKENSHIFT ? 0x20u : 0u)
    | (MOE_ENABLE               ? 0x40u : 0u)   // [MOE] BIN tag berubah
    | ((uint32_t)(MOE_ENABLE ? MOE_TOP_K   : 0) << 8)   // mix top_k
    | ((uint32_t)(MOE_ENABLE ? MOE_EXPERTS : 0) << 16); // mix experts
static constexpr uint32_t MODERN_BIN_TAG = 0x4D4F4431u ^ (MODERN_FEATURE_FLAGS * 0x9E3779B9u);
// --- Guard konsistensi (compile-time) --------------------
static_assert(DIM % GQA_HEADS == 0, "DIM harus habis dibagi GQA_HEADS");
static_assert((DIM / GQA_HEADS) % 2 == 0, "head_dim harus genap untuk RoPE");
static_assert(MODERN_SINK_TOKENS >= 0 && MODERN_SINK_TOKENS < MAXLEN,
              "MODERN_SINK_TOKENS harus 0..MAXLEN-1 dan sama dengan sink_size dataset");
static_assert(MODERN_GATE_SCALE > 0.0f, "MODERN_GATE_SCALE harus positif");
static_assert(MODERN_ATTN_LOGIT_CAP > 0.0f && MODERN_DECAY_MAX > 0.0f,
              "cap dan decay harus positif");
// =========================================================
// BARU v5.0 — REMOTE STOP (dashboard target stop)
// ---------------------------------------------------------
// dashboard_server.py menulis STOP_FLAG_PATH saat target
// prediksi tersentuh; trainer cek tiap epoch -> stop graceful
// (restore best + export). STATS_PATH = file polling statistik
// yang dibaca dashboard.html.
// =========================================================
static const char* STOP_FLAG_PATH = "stop_training.flag";
static const char* STATS_PATH     = "training_stats.json";
static const char* CHECKPOINT_META_PATH = "spok_ckpt.json";   // [CKPT] metadata
// =========================================================
// FOLDER DATASET
// =========================================================
static const char* DATASET_DIR      = "datasets";
static constexpr int DATASET_MIN_WORDS = 2;
static constexpr int DATASET_MAX_WORDS = 128;
// Token spesial
static const char* PAD_TOKEN = "<pad>";
static const char* UNK_TOKEN = "<unk>";
static const char* EOS_TOKEN = "<eos>";
// =========================================================
// STRUCTURED GENERATION  (+ sampling — MSP2)
// =========================================================
static constexpr int   GEN_MAX_NEW_TOKENS     = 48;   // batas keras token baru
static constexpr int   GEN_MIN_NEW_TOKENS     = 1;    // min token sebelum EOS diizinkan
static constexpr float GEN_TEMPERATURE        = 0.80f;// suhu softmax (1.0 = netral)
static constexpr int   GEN_TOP_K              = 12;   // top-K (0 = nonaktif)
static constexpr float GEN_REPETITION_PENALTY = 1.3f; // >1 penalti pengulangan
static constexpr float GEN_MIN_CONFIDENCE     = 0.02f;// henti dini jika conf < nilai ini
// --- BARU MSP2: nucleus / sampling mode ---
static constexpr float GEN_TOP_P              = 0.90f;// nucleus; 1.0 = nonaktif (legacy greedy)
static constexpr int   GEN_SAMPLE_MODE        = 1;    // 0 = greedy legacy, 1 = sampling
// =========================================================
// CANONICAL VOCAB (FALLBACK)
// =========================================================
static const char* VOCAB[] = {
    "<pad>", "<unk>", "saya", "aku", "kamu", "dia", "ayah", "ibu", "adik", "kakak",
    "guru", "siswa", "petani", "dokter", "polisi", "anak", "mereka", "kami", "kita", "tono", "siti", "budi",
    "makan", "minum", "membaca", "menulis", "bermain", "pergi", "tidur", "memasak", "belajar", "mengajar", "bekerja", "menyanyi", "menari",
    "berlari", "duduk", "melihat", "mendengar", "membeli", "menjual", "mengambil",
    "nasi", "air", "buku", "surat", "bola", "roti", "daging", "sayur", "buah", "susu", "kopi", "teh", "mobil", "motor", "sepeda", "uang",
    "baju", "sepatu", "mainan", "gambar", "pagi", "malam", "siang", "kemarin", "besok", "sekarang", "tadi",
    "senang", "cepat", "rajin", "pelan", "rumah", "sekolah", "pasar", "kantor", "jalan", "taman", "pantai", "gunung", "sawah",
    "<eos>"
};
static const char* RAW_CORPUS[] = {
    "saya makan nasi pagi",      "aku minum air malam",       "kamu membaca buku siang",
    "dia menulis surat kemarin", "ayah bermain bola besok",   "ibu memasak sayur sekarang",
    "adik tidur roti tadi",      "kakak belajar buah pagi",   "guru mengajar susu malam",
    "siswa menyanyi kopi siang", "petani menari teh kemarin", "dokter berlari mobil besok",
    "polisi duduk motor sekarang", "anak melihat sepeda tadi", "mereka mendengar uang pagi",
    "kami membeli baju malam",   "kita menjual sepatu siang", "tono mengambil mainan kemarin",
    "siti bekerja gambar besok", "budi membaca surat tadi"
};
static constexpr int RAW_CORPUS_SIZE = 20;
struct Sample {
    int ids[MAXLEN];
    int targets[MAXLEN];
    int labels[MAXLEN];
    int next_word;
    int prefix_len;
};
struct Sentence { int s, p, o, k; };
static const Sentence CORPUS[] = {
    {2,  22, 42, 62}, {3,  23, 43, 63}, {4,  24, 44, 64}, {5,  25, 45, 65},
    {6,  26, 46, 66}, {7,  29, 49, 67}, {8,  28, 47, 68}, {9,  30, 50, 62},
    {10, 31, 51, 63}, {11, 33, 52, 64}, {12, 34, 53, 65}, {13, 35, 54, 66},
    {14, 36, 55, 67}, {15, 37, 56, 68}, {16, 38, 57, 62}, {17, 39, 58, 63},
    {18, 40, 59, 64}, {19, 41, 60, 65}, {20, 32, 61, 66}, {21, 24, 45, 68}
};
static constexpr int CORPUS_SIZE  = 20;
static constexpr int DATASET_SIZE = CORPUS_SIZE * 4;
static Sample get_sample(int idx) {
    Sample s;
    for (int i = 0; i < MAXLEN; i++) { s.ids[i] = 0; s.targets[i] = 0; s.labels[i] = 0; }
    int sentence_idx = idx / 4;
    int prefix_level = idx % 4;
    const Sentence& sent = CORPUS[sentence_idx];
    const Sentence& next_sent = CORPUS[(sentence_idx + 1) % CORPUS_SIZE];
    int words[4]   = {sent.s, sent.p, sent.o, sent.k};
    int classes[4] = {1, 2, 3, 4};
    int len = prefix_level + 1;
    for (int i = 0; i < len && i < MAXLEN; i++) { s.ids[i] = words[i]; s.labels[i] = classes[i]; }
    s.prefix_len = len;
    s.next_word = (prefix_level < 3) ? words[prefix_level + 1] : next_sent.s;
    s.targets[len - 1] = s.next_word;
    return s;
}
static Sample make_sample(std::mt19937& rng) { return get_sample((int)(rng() % DATASET_SIZE)); }
