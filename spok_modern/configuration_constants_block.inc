// =============================================================================
//  §11 IMPLEMENTASI
// =============================================================================

// -----------------------------------------------------------------------------
//  BLOK KONSTANTA — BEGIN (salin utuh ke spok_config.h bila memakai
//  #define SPOK_MODERN_CUSTOM_CONFIG)
// -----------------------------------------------------------------------------
#ifndef SPOK_MODERN_CUSTOM_CONFIG

// --- Saklar utama & per fitur -------------------------------------------------
static constexpr bool  MODERN_ENABLE            = true;   // master (false = v5.0 persis)
static constexpr bool  MODERN_ENABLE_FORGET     = true;   // M3 FoX decay
static constexpr bool  MODERN_ENABLE_SINK       = true;   // M2 learnable sink
static constexpr bool  MODERN_ENABLE_HEADGATE   = true;   // M4 gated attention
static constexpr bool  MODERN_ENABLE_LOGITGUARD = true;   // M5 cap + z-loss
static constexpr bool  MODERN_ENABLE_TOKENSHIFT = false;  // M7 opsional

// --- Batas numerik ------------------------------------------------------------
static constexpr float MODERN_ATTN_LOGIT_CAP    = 30.0f;  // M1: |cap| < 30
static constexpr float MODERN_DECAY_MAX         = 30.0f;  // M3: D >= -30
static constexpr float MODERN_FORGET_Z_CLAMP    = 12.0f;  // M3: |z_f| <= 12
static constexpr float MODERN_SINK_CLAMP        = 12.0f;  // M2: |λ| <= 12
static constexpr float MODERN_FINAL_LOGIT_CAP   = 20.0f;  // M5: |z| < 20
static constexpr float MODERN_ZLOSS_WEIGHT      = 1e-4f;  // M5: λz

// --- Inisialisasi -------------------------------------------------------------
static constexpr float MODERN_GATE_SCALE        = 2.0f;   // g = 2σ(z) → 1.0 di init
static constexpr float MODERN_SINK_INIT         = -3.0f;  // λ awal (massa < 5%)
static constexpr float MODERN_SHIFT_INIT        = 0.90f;  // μ awal token-shift
static constexpr int   MODERN_SINK_TOKENS       = 2;      // HARUS = sink_size dataset

// --- Optimizer modul baru -----------------------------------------------------
static constexpr float MODERN_ATAN2_SCALE       = 1.0f;   // |u| <= π
static constexpr float MODERN_UPDATE_CLIP       = 4.0f;   // pengaman, praktis inert
static constexpr float MODERN_WEIGHT_CLIP       = 5.0f;   // selaras WEIGHT_CLIP
static constexpr float MODERN_WD                = 1e-4f;  // decoupled, bobot saja
static constexpr bool  MODERN_CAUTIOUS          = true;   // masking searah gradien

// --- Tag layout biner ---------------------------------------------------------
static constexpr uint32_t MODERN_BIN_TAG        = 0x4D4F4431u; // "MOD1"

#endif // SPOK_MODERN_CUSTOM_CONFIG
// -----------------------------------------------------------------------------
//  BLOK KONSTANTA — END
// -----------------------------------------------------------------------------

// Penegakan invarian I1 pada compile time: bila cap + decay melewati 80,
// rentang skor tidak lagi dijamin aman untuk exp tanpa clamp tambahan.
static_assert(MODERN_ATTN_LOGIT_CAP + MODERN_DECAY_MAX <= 80.0f,
              "MSP-1: ATTN_LOGIT_CAP + DECAY_MAX harus <= 80 agar exp softmax aman.");
static_assert(MODERN_SINK_TOKENS >= 0, "MSP-1: MODERN_SINK_TOKENS tidak boleh negatif.");
static_assert(MODERN_GATE_SCALE > 0.0f, "MSP-1: MODERN_GATE_SCALE harus positif.");

