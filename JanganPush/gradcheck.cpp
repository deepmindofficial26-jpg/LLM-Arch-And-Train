// =========================================================
// gradcheck.cpp — Numerical gradient check untuk 1 TransformerBlock
//
// Kompilasi (TANPA -DEMSCRIPTEN):
//   g++ -O2 -std=c++17 -o gradcheck gradcheck.cpp
//
// Jalankan:
//   ./gradcheck
// =========================================================

// Trik: rename main() di spok_xnor.cpp agar tidak bentrok dengan main() kita.
// Ini TIDAK mengaktifkan jalur Emscripten, hanya mengganti nama simbol.
#define main spok_native_main_unused
#include "spok_xnor.cpp"
#undef main

#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <functional>

// =========================================================
// Body identik dengan versi sebelumnya — mulai dari sini.
// =========================================================

// ---- Utilitas: hitung loss scalar dari 1 blok ---------------------------
static float block_loss(TransformerBlock& B,
                        const std::vector<float>& x, int seq_len) {
    std::vector<float> out((size_t)seq_len * B.dim, 0.0f);
    std::vector<float> aw;
    B.forward(x.data(), seq_len, out.data(), aw);
    float L = 0.0f;
    for (float v : out) L += 0.5f * v * v;
    return L;
}

static float block_fwd_bwd(TransformerBlock& B,
                           const std::vector<float>& x, int seq_len,
                           std::vector<float>* gi_out) {
    std::vector<float> out((size_t)seq_len * B.dim, 0.0f);
    std::vector<float> aw;
    B.forward(x.data(), seq_len, out.data(), aw);

    float L = 0.0f;
    for (float v : out) L += 0.5f * v * v;

    std::vector<float> go(out.size());
    for (size_t i = 0; i < out.size(); i++) go[i] = out[i];

    std::vector<float> gi((size_t)seq_len * B.dim, 0.0f);
    B.backward(x.data(), seq_len, go.data(), aw, gi.data(), /*lr=*/0.0f);
    if (gi_out) *gi_out = gi;
    return L;
}

int main() {
    printf("=== Gradient Check: Isolated TransformerBlock ===\n\n");

    const int DIM      = 64;
    const int HEADS    = 4;
    const int FFN_DIM  = 128;
    const int SEQ_LEN  = 6;
    const int SAMPLES  = 10;

    std::mt19937 rng(777);
    TransformerBlock B;
    B.init(DIM, HEADS, FFN_DIM, rng);

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t)SEQ_LEN * DIM);
    for (auto& v : x) v = nd(rng);

    printf("Block: DIM=%d HEADS=%d FFN_DIM=%d SEQ_LEN=%d\n", DIM, HEADS, FFN_DIM, SEQ_LEN);
    printf("Samples per group: %d, finite-diff h=1e-3\n\n", SAMPLES);

    // ----------------------------------------------------------------
    // Langkah 1: jalankan SATU backward dengan lr=0 dari state bersih
    // (m_* = 0 setelah init) untuk mengekstrak gradien mentah.
    // m_* = (1-beta1) * g_raw  =>  g_raw = m_* / (1-beta1) = m_* / 0.1
    // ----------------------------------------------------------------
    {
        std::vector<float> out((size_t)SEQ_LEN * DIM, 0.0f);
        std::vector<float> aw;
        B.forward(x.data(), SEQ_LEN, out.data(), aw);
        std::vector<float> go(out.size());
        for (size_t i = 0; i < out.size(); i++) go[i] = out[i];
        std::vector<float> gi((size_t)SEQ_LEN * DIM, 0.0f);
        B.backward(x.data(), SEQ_LEN, go.data(), aw, gi.data(), /*lr=*/0.0f);
        // lr=0 -> parameter TIDAK berubah, m_* berisi (1-beta1)*g_raw
    }

    // ----------------------------------------------------------------
    // Langkah 2: ekstrak gradien mentah dari Adam first moment.
    // ----------------------------------------------------------------
    std::vector<float> g_raw;
    auto push_m = [&](const std::vector<float>& m) {
        for (float v : m) g_raw.push_back(v / (1.0f - ADAM_BETA1));
    };
    push_m(B.ln1.m_gamma); push_m(B.ln2.m_gamma);
    push_m(B.attn.q_proj.m_w); push_m(B.attn.q_proj.m_b);
    push_m(B.attn.k_proj.m_w); push_m(B.attn.k_proj.m_b);
    push_m(B.attn.v_proj.m_w); push_m(B.attn.v_proj.m_b);
    push_m(B.attn.out_proj.m_w); push_m(B.attn.out_proj.m_b);
    push_m(B.attn.m_qn); push_m(B.attn.m_kn);
    push_m(B.ffn.fc1.m_w); push_m(B.ffn.fc1.m_b);
    push_m(B.ffn.gate.m_w); push_m(B.ffn.gate.m_b);
    push_m(B.ffn.fc2.m_w); push_m(B.ffn.fc2.m_b);
    push_m(B.m_as); push_m(B.m_fs);

    // ----------------------------------------------------------------
    // Langkah 3: daftar grup & offset ke g_raw.
    // ----------------------------------------------------------------
    struct Group { std::string name; size_t offset; size_t size; };
    std::vector<Group> groups;
    size_t off = 0;
    auto add_group = [&](const std::string& n, size_t sz) {
        groups.push_back({n, off, sz});
        off += sz;
    };
    add_group("ln1.gamma",       DIM);
    add_group("ln2.gamma",       DIM);
    add_group("attn.q_proj.w",   (size_t)DIM*DIM);   add_group("attn.q_proj.b", DIM);
    add_group("attn.k_proj.w",   (size_t)DIM*DIM);   add_group("attn.k_proj.b", DIM);
    add_group("attn.v_proj.w",   (size_t)DIM*DIM);   add_group("attn.v_proj.b", DIM);
    add_group("attn.out_proj.w", (size_t)DIM*DIM);   add_group("attn.out_proj.b", DIM);
    add_group("attn.qn_gamma",   DIM);
    add_group("attn.kn_gamma",   DIM);
    add_group("ffn.fc1.w",       (size_t)DIM*FFN_DIM);  add_group("ffn.fc1.b", FFN_DIM);
    add_group("ffn.gate.w",      (size_t)DIM*FFN_DIM);  add_group("ffn.gate.b", FFN_DIM);
    add_group("ffn.fc2.w",       (size_t)FFN_DIM*DIM);  add_group("ffn.fc2.b", DIM);
    add_group("attn_scale",      DIM);
    add_group("ffn_scale",       DIM);

    // ----------------------------------------------------------------
    // Langkah 4: helper ambil vector<float>* per nama grup.
    // ----------------------------------------------------------------
    auto get_param_vec = [&](TransformerBlock& b, const std::string& n) -> std::vector<float>* {
        if (n == "ln1.gamma")       return &b.ln1.gamma;
        if (n == "ln2.gamma")       return &b.ln2.gamma;
        if (n == "attn.q_proj.w")   return &b.attn.q_proj.w;
        if (n == "attn.q_proj.b")   return &b.attn.q_proj.bias;
        if (n == "attn.k_proj.w")   return &b.attn.k_proj.w;
        if (n == "attn.k_proj.b")   return &b.attn.k_proj.bias;
        if (n == "attn.v_proj.w")   return &b.attn.v_proj.w;
        if (n == "attn.v_proj.b")   return &b.attn.v_proj.bias;
        if (n == "attn.out_proj.w") return &b.attn.out_proj.w;
        if (n == "attn.out_proj.b") return &b.attn.out_proj.bias;
        if (n == "attn.qn_gamma")   return &b.attn.qn_gamma;
        if (n == "attn.kn_gamma")   return &b.attn.kn_gamma;
        if (n == "ffn.fc1.w")       return &b.ffn.fc1.w;
        if (n == "ffn.fc1.b")       return &b.ffn.fc1.bias;
        if (n == "ffn.gate.w")      return &b.ffn.gate.w;
        if (n == "ffn.gate.b")      return &b.ffn.gate.bias;
        if (n == "ffn.fc2.w")       return &b.ffn.fc2.w;
        if (n == "ffn.fc2.b")       return &b.ffn.fc2.bias;
        if (n == "attn_scale")      return &b.attn_scale;
        if (n == "ffn_scale")       return &b.ffn_scale;
        return nullptr;
    };

    // ----------------------------------------------------------------
    // Langkah 5: finite-difference vs gradien mentah.
    // ----------------------------------------------------------------
    const float H = 1e-3f;
    printf("%-22s %6s %12s %12s %8s\n", "group", "n", "max_rel", "mean_rel", "status");
    printf("-----------------------------------------------------------------\n");

    bool all_pass = true;
    for (auto& g : groups) {
        std::vector<float>* pvec = get_param_vec(B, g.name);
        if (!pvec || pvec->empty()) {
            printf("  ?? %s: tidak ditemukan\n", g.name.c_str());
            continue;
        }

        std::mt19937 rng_s(999);
        std::uniform_int_distribution<int> pick(0, (int)pvec->size() - 1);

        double max_rel = 0.0, sum_rel = 0.0;
        int cnt = 0;

        int n_samples = std::min(SAMPLES, (int)pvec->size());
        for (int s = 0; s < n_samples; s++) {
            int i = pick(rng_s);
            float orig = (*pvec)[i];

            (*pvec)[i] = orig + H;
            float Lp = block_loss(B, x, SEQ_LEN);

            (*pvec)[i] = orig - H;
            float Lm = block_loss(B, x, SEQ_LEN);

            (*pvec)[i] = orig;

            double num = (double)(Lp - Lm) / (2.0 * H);
            double ana = (double)g_raw[g.offset + i];
            double denom = std::max(1e-4, std::fabs(num) + std::fabs(ana));
            double rel = std::fabs(num - ana) / denom;

            if (rel > max_rel) max_rel = rel;
            sum_rel += rel;
            cnt++;
        }

        double mean_rel = (cnt > 0) ? sum_rel / cnt : 0.0;
        const char* status = (max_rel < 1e-2) ? "PASS"
                           : (max_rel < 5e-2) ? "warn"
                                              : "FAIL";
        if (max_rel >= 5e-2) all_pass = false;
        printf("%-22s %6d %12.3e %12.3e %8s\n",
               g.name.c_str(), cnt, max_rel, mean_rel, status);
    }

    printf("\n");
    printf("Toleransi: max_rel < 1e-2 = PASS, < 5e-2 = warn, >= 5e-2 = FAIL\n");
    printf("(float32 finite-diff h=1e-3 noise floor ~ 1e-3..1e-2)\n\n");

    if (all_pass) {
        printf(">>> RESULT: SEMUA PASS — backward konsisten dengan forward.\n");
        return 0;
    } else {
        printf(">>> RESULT: ADA GRUP YANG FAIL — periksa MATH-FIX 1/2/3.\n");
        return 1;
    }
}
