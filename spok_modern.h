#pragma once
// =============================================================================
//  spok_modern.h
//  SPOK — MODERN STABILITY & SELECTIVITY PACK  (MSP-1)
//  Target host : spok_xnor.cpp  v5.0-Hardened  (XNOR-Transformer Engine)
//  Basis config: spok_config.h  (MAXLEN=12, DIM=64, N_BLOCKS=8, GQA_HEADS=4)
//  Sifat       : header-only, single translation unit, C++11, tanpa dependensi
//                eksternal, tanpa BLAS, aman untuk native gcc/clang & Emscripten.
//
// =============================================================================
//  DAFTAR ISI
// =============================================================================
//   §0  Filosofi desain & kontrak keamanan
//   §1  Ledger riset (diadopsi / ditolak + alasan teknis)
//   §2  Matematika lengkap + penurunan backward tiap modul
//   §3  Invarian numerik (bukti, bukan asumsi)
//   §4  Interaksi dengan pipeline & blok lain (forward + backward dataflow)
//   §5  Peta integrasi ke spok_xnor.cpp (anchor presisi)
//   §6  Serialisasi biner & kompatibilitas versi
//   §7  Kompleksitas komputasi & memori
//   §8  Konstanta konfigurasi (default & panduan tuning)
//   §9  Prosedur verifikasi (self-test gradien + protokol A/B)
//   §10 Rollback & manajemen risiko
//   §11 IMPLEMENTASI
//
// =============================================================================
//  §0  FILOSOFI DESAIN & KONTRAK KEAMANAN
// =============================================================================
//  Model Anda BUKAN model besar. DIM=64, 8 blok, jendela 12 token, dataset
//  bisa 20 kalimat (fallback) atau ribuan kalimat (folder). Masalah utama model
//  sekelas ini bukan "kurang kapasitas", melainkan:
//
//   (R1) ALOKASI ATENSI PAKSA.
//        Softmax wajib berjumlah 1. Ketika sebuah head tidak punya informasi
//        berguna di konteks, ia tetap menyebarkan massa probabilitas ke token
//        acak. Pada model kecil dengan sedikit head (4), noise ini tidak bisa
//        "dirata-ratakan" oleh head lain. Efek nyatanya: jawaban terbawa topik
//        kalimat lain (topik campuran saat inferensi/generasi).
//
//   (R2) DECAY POSISI BUTA ISI.
//        ALiBi `slope*(j-i)` hanya tahu jarak, tidak tahu bahwa posisi j dan i
//        berada di dua topik berbeda. Saat sliding-window menggeser kalimat
//        baru masuk, sisa kalimat lama tetap menarik atensi dengan bobot yang
//        sama seperti saat masih satu topik.
//
//   (R3) GRADIEN MATI MENDADAK.
//        Hard clamp `s = clamp(s,-60,60)` punya turunan 0 di luar batas. Ketika
//        gamma QK-Norm melayang naik (GAMMA_MAX=5 → skor bisa ±100), sebagian
//        baris atensi masuk daerah mati dan berhenti belajar permanen.
//
//   (R4) MASSIVE ACTIVATIONS.
//        Tanpa gating, satu kanal residual bisa membesar ekstrem dan mendominasi
//        RMSNorm seluruh token; LayerScale statis tidak bisa mematikannya secara
//        kondisional per-token.
//
//   (R5) LOGIT HEAD MELEDAK.
//        lm_head tidak dibatasi. Dengan vocab folder yang tumbuh, logit bisa
//        membesar tanpa batas → exp overflow path, loss spike, confidence rusak.
//
//   (R6) OPTIMIZER RAPUH.
//        `m/(sqrt(v)+eps)` sensitif terhadap eps saat v sangat kecil; weight
//        decay di kode lama masih COUPLED (masuk ke dalam update adaptif),
//        bukan AdamW decoupled yang benar.
//
//  KONTRAK KEAMANAN YANG DIPEGANG FILE INI (tidak boleh dilanggar):
//   K1. IDENTITY-AT-INIT. Pada epoch 0, seluruh modul aktif menghasilkan output
//       yang (secara numerik) identik dengan v5.0, kecuali satu komponen yang
//       deviasinya dibatasi dan didokumentasikan (M2, sink init = -3 → <5% massa).
//       Artinya: kurva training awal tidak boleh berubah drastis; perbaikan
//       datang dari kemampuan belajar tambahan, bukan dari re-inisialisasi.
//   K2. TIDAK ADA RUMUS LAMA YANG DIUBAH SEMBARANGAN. RoPE, QK-Norm per-head,
//       SwiGLU, LayerScale, RMSNorm, label smoothing, role-head, clipping
//       GRAD_CLIP, jadwal LR cosine+warm-restart: semuanya TETAP.
//   K3. BACKWARD EKSAK. Setiap modul punya turunan analitik yang diturunkan di
//       §2 dan diverifikasi otomatis oleh finite-difference di §9.
//   K4. LAYOUT BINER INVARIAN TERHADAP FLAG. Parameter tetap dialokasikan dan
//       diserialisasi walau fitur dimatikan, sehingga file .bin tidak pernah
//       berubah ukuran hanya karena toggle. Yang berubah hanya BIN_VERSION.
//   K5. NOL ALOKASI DI HOT LOOP. Semua buffer scratch adalah anggota struct
//       yang di-resize sekali, bukan std::vector lokal di dalam loop token.
//   K6. GRADIENT INPUT SELALU PAKAI BOBOT LAMA. Semua akumulasi gradien input
//       selesai sebelum langkah optimizer menyentuh bobot.
//   K7. SATU NAMESPACE. Semua simbol ada di `namespace modern`, sehingga tidak
//       mungkin bertabrakan dengan `clampf`, `Linear`, `stable_sigmoid`,
//       `grad_ok`, `RMSNorm` milik spok_xnor.cpp.
//
// =============================================================================
//  §1  LEDGER RISET
// =============================================================================
//  DIADOPSI:
//   [M1] Attention logit soft-capping — Gemma-2 (Google DeepMind, 2024).
//        s <- C*tanh(s/C). Menggantikan hard clamp, bounded & mulus.
//   [M2] Learnable attention sink / off-by-one softmax — Evan Miller (2023),
//        dipakai produksi pada gpt-oss (2025) sebagai logit sink per-head.
//        Menambah satu logit virtual tanpa value → head boleh "tidak melihat".
//   [M3] Forgetting Transformer (FoX) — Lin et al., ICLR 2025.
//        Bias ALiBi diganti cumsum log-sigmoid gate yang bergantung data.
//   [M4] Gated Attention (head-specific elementwise sigmoid gate) —
//        Qwen team (2025), dipakai pada Qwen3-Next. Diletakkan SETELAH SDPA,
//        SEBELUM out_proj. Terbukti menghapus massive activation & sink paksa.
//   [M5] Final logit soft-cap (Gemma-2) + router/logit z-loss (ST-MoE/PaLM 2022).
//   [M6] Cautious Optimizer (Liang et al., 2024) + Adam-atan2 (Everett et al.,
//        2024, "Scaling Exponents Across Parameterizations and Optimizers")
//        + weight decay decoupled (AdamW, Loshchilov & Hutter 2019).
//   [M7-opsional] Token-Shift / short causal mixing — RWKV time-mixing &
//        depthwise causal conv pada Mamba/Griffin/Based. Default OFF.
//
//  DITOLAK (dengan alasan teknis spesifik untuk arsitektur ANDA):
//   - Differential Attention (DIFF Transformer, 2024): butuh 2 peta softmax per
//     head + GroupNorm + reparametrization λ. Dengan head_dim=16 dan 4 head,
//     pemecahan sub-head membuat head_dim efektif 8 → RoPE hanya punya 4 pasang
//     frekuensi, resolusi posisi turun. Manfaatnya (denoising atensi) sudah
//     dicakup M2+M3 dengan biaya jauh lebih kecil dan backward jauh lebih pendek.
//   - Multi-head Latent Attention / GQA sejati: mengubah bentuk tensor q/k/v dan
//     seluruh serialisasi. Terlalu invasif untuk target "lapisan kecil krusial".
//   - Hyper-Connections (ByteDance 2024): memperluas residual stream ×n →
//     memori & bandwidth naik n kali pada model yang justru ingin tetap ringan.
//   - nGPT (NVIDIA 2024): semua representasi di hypersphere; menuntut rewrite
//     RMSNorm + Linear + init + LR regime total. Risiko regresi tinggi.
//   - Scalable-Softmax / SSMax (2025): mengalikan logit dengan s*log(n). Jendela
//     Anda tetap (MAXLEN=12) dan sudah ada decay posisi; menumpuk tiga mekanisme
//     penskalaan logit membuat kalibrasi tidak terkontrol.
//   - Sandwich/Post-Norm (Gemma-2): redundan dengan LayerScale + QK-Norm yang
//     sudah ada; menambah dua RMSNorm per blok = biaya tanpa manfaat terukur.
//   - Dynamic Tanh / DyT (2025): menggantikan normalisasi. RMSNorm Anda sudah
//     stabil dan backward-nya sudah diaudit; tidak ada masalah yang perlu ditambal.
//   - Value-Residual / ResFormer: butuh plumbing lintas blok (blok 0 → blok b),
//     merusak independensi blok dan format snapshot.
//   - Muon / Shampoo / SOAP: butuh matriks preconditioner & Newton-Schulz per
//     bobot; tidak sepadan untuk CPU/WASM single-thread.
//   - Mixture-of-Depths / early-exit: mengubah alur kontrol training & akurasi
//     per-posisi yang jadi metrik utama Anda.
//
// =============================================================================
//  §2  MATEMATIKA LENGKAP + PENURUNAN BACKWARD
// =============================================================================
//  Notasi: L = seq_len, d = DIM, H = num_heads, dh = d/H, i = posisi query,
//          j = posisi key (j <= i, kausal), S = MODERN_SINK_TOKENS (=2).
//
// -----------------------------------------------------------------------------
//  M1 — SOFT-CAP SKOR ATENSI
// -----------------------------------------------------------------------------
//   raw_ij = (q_i · k_j) / sqrt(dh)          [setelah RoPE + QK-Norm, TETAP]
//   cap(x) = C * tanh(x / C),  C = MODERN_ATTN_LOGIT_CAP
//   cap'(x) = 1 - tanh(x/C)^2
//   Sifat: |cap(x)| < C selalu; cap(x) ≈ x untuk |x| << C; cap'(x) > 0 selalu
//          (tidak pernah tepat 0 sampai float underflow) → tidak ada gradien mati.
//   Backward: dL/draw_ij = dL/ds_ij * cap'(raw_ij)
//             lalu dq_i += (dL/draw_ij / sqrt(dh)) * k_j
//                  dk_j += (dL/draw_ij / sqrt(dh)) * q_i
//
// -----------------------------------------------------------------------------
//  M2 — LEARNABLE SINK (softmax off-by-one)
// -----------------------------------------------------------------------------
//   Z_i        = exp(λ_h) + Σ_{j<=i} exp(s_ij)
//   a_ij       = exp(s_ij) / Z_i
//   a_i,sink   = exp(λ_h)  / Z_i          ← TIDAK punya value vector
//   o_i        = Σ_{j<=i} a_ij * v_j      ← sink menyumbang vektor nol
//
//   PENURUNAN BACKWARD (kunci: gradien hulu untuk a_sink adalah 0):
//     g_ij := <dL/do_i, v_j>        ,  g_i,sink := 0
//     T_i  := Σ_{k ∈ {sink} ∪ j<=i} a_ik * g_ik = Σ_{j<=i} a_ij * g_ij
//     dL/ds_ij = a_ij * (g_ij - T_i)
//     dL/dλ_h  = Σ_i a_i,sink * (0 - T_i) = -Σ_i a_i,sink * T_i
//   Jadi rumus softmax-backward lama TETAP, hanya ditambah satu suku skalar.
//   a_i,sink direkonstruksi sebagai (1 - Σ_j a_ij) → tidak perlu buffer tambahan
//   dan konsisten sempurna dengan aw yang sudah disimpan host.
//
//   Interaksi penting: λ_h ثابت (tidak bergantung jarak), sedangkan bias FoX
//   makin negatif terhadap jarak. Akibatnya, untuk baris panjang di mana semua
//   key sudah "dilupakan", sink otomatis jadi pilihan paling murah → head benar-
//   benar bisa no-op. Inilah mekanisme anti-campuran-topik yang utama.
//
// -----------------------------------------------------------------------------
//  M3 — FORGET DECAY (FoX), PENGGANTI ALiBi
// -----------------------------------------------------------------------------
//   z_t^h = (W_f x_t)_h + b_f^h                       (proyeksi d -> H)
//   f_t^h = sigmoid(clamp(z_t^h, ±ZMAX))
//   c_t^h = Σ_{k<=t} log f_k^h                        (cumsum, log-sigmoid stabil)
//   D_ij^h = 0                                        jika j < S   (sink exempt)
//          = max(c_i^h - c_j^h, -DECAY_MAX)           jika j >= S
//   s_ij   = cap(raw_ij) + D_ij^h
//
//   INIT IDENTIK ALiBi:
//     W_f = 0, b_f^h = logit(exp(-slope_h)), slope_h = 2^{-(h+1)}
//     ⇒ log f^h = -slope_h ⇒ D_ij = -(i-j)*slope_h = slope_h*(j-i)
//     ⇒ PERSIS rumus ALiBi v5.0 `s += slope * dist`, termasuk pengecualian j<2.
//
//   PENURUNAN BACKWARD:
//     D_ij = c_i - c_j  ⇒  ∂D_ij/∂c_m = [m==i] - [m==j]
//     dc_m = Σ_{pasangan aktif} dL/ds_ij * ([m==i] - [m==j])
//          diimplementasikan O(1) per pasangan: dc_i += ds ; dc_j -= ds
//     c_m = Σ_{k<=m} log f_k  ⇒  ∂c_m/∂log f_k = [k <= m]
//     dL/dlog f_k = Σ_{m>=k} dc_m                  (REVERSE CUMSUM)
//     log f = log sigmoid(z) ⇒ d(log f)/dz = 1 - sigmoid(z) = 1 - f
//     dL/dz_k = dL/dlog f_k * (1 - f_k)            (0 bila z kena clamp)
//     lalu W_f, b_f menerima gradien lewat backward proyeksi standar.
//
//   BUKTI KONSISTENSI SINK: untuk k < S, tidak ada pasangan (i,j) dengan j>=S
//   yang memakai log f_k (karena D menjumlah k dari j+1..i, dan j>=S ⇒ k>S).
//   Reverse-cumsum menghasilkan Σ_m dc_m = 0 secara teleskopik, sehingga
//   dL/dlog f_0 = dL/dlog f_1 = 0 otomatis. Tidak perlu kode khusus.
//
//   FLOOR: pasangan yang D-nya menyentuh -DECAY_MAX dianggap tidak aktif
//   (subgradien 0) → dc tidak diakumulasi. Konsisten forward/backward.
//
// -----------------------------------------------------------------------------
//  M4 — HEAD-WISE OUTPUT GATING
// -----------------------------------------------------------------------------
//   z_t = W_g x_t + b_g                              (proyeksi d -> d)
//   g_td = GSCALE * sigmoid(z_td),  GSCALE = 2
//   o~_td = g_td * o_td                              (o = keluaran SDPA concat)
//   out_t = out_proj(o~_t)                           [TETAP milik host]
//
//   INIT IDENTIK: W_g = 0, b_g = 0 ⇒ g = 2*0.5 = 1.0 tepat ⇒ o~ = o.
//   (GSCALE=2 adalah reparametrisasi trivial dari gate sigmoid standar; faktor 2
//    diserap out_proj. Dipilih agar kontrak K1 terpenuhi eksak.)
//
//   BACKWARD:
//     dL/do_td  = g_td * dL/do~_td
//     dL/dz_td  = (dL/do~_td * o_td) * dg/dz
//     dg/dz     = GSCALE * σ(1-σ) = g * (1 - g/GSCALE)
//     dL/dx_t  += W_g^T dL/dz_t
//
//   Letaknya SETELAH SDPA dan SEBELUM out_proj (bukan setelah out_proj), sesuai
//   ablation Qwen: gating harus bisa mematikan kontribusi per-head-per-kanal
//   sebelum dicampur out_proj, agar tidak bisa "dibatalkan" oleh proyeksi.
//
// -----------------------------------------------------------------------------
//  M5 — FINAL LOGIT CAP + Z-LOSS
// -----------------------------------------------------------------------------
//   z_v  = cap(raw_v; Cf) = Cf * tanh(raw_v / Cf)
//   logZ = logsumexp(z)                       (stabil, max-subtraction)
//   L_z  = λz * (logZ)^2                      per posisi, dirata-rata atas L
//   dL_z/dz_v = 2 λz logZ * softmax(z)_v
//
//   GRADIEN TOTAL TERHADAP raw (PENTING — z-loss adalah fungsi z yang SUDAH
//   dicap, jadi ia JUGA harus melewati cap'):
//     dL/draw_v = ( dl_v + 2 λz logZ p_v / L ) * (1 - tanh(raw_v/Cf)^2)
//   Kesalahan umum: menambahkan suku z-loss setelah mengalikan cap'. Itu salah
//   dan akan terdeteksi oleh selftest §9. Implementasi di bawah sudah benar.
//
// -----------------------------------------------------------------------------
//  M6 — CAUTIOUS ADAM-atan2-W
// -----------------------------------------------------------------------------
//   m_t = β1 m + (1-β1) g
//   v_t = β2 v + (1-β2) g^2
//   m̂ = m / max(1-β1^t, BC_FLOOR) ; v̂ = v / max(1-β2^t, BC_FLOOR)
//   u  = A * atan2(m̂, sqrt(v̂))                ← TANPA eps, scale-invariant
//        atan2(0,0) = 0 (terdefinisi) → parameter mati tidak bergerak.
//        |u| <= A*π → update terbounded secara struktural, bukan lewat clamp.
//   mask_i = 1 jika u_i * g_i > 0 else 0       (Cautious: hanya searah gradien)
//   rescale = n_valid / max(n_mask, 1)         (menjaga skala langkah rata-rata)
//   θ ← θ - lr * (u_i * mask_i * rescale) - lr * wd * θ    ← WD DECOUPLED
//   θ ← clamp(θ, θmin, θmax)
//   Catatan: WD hanya dikenakan pada bobot matriks, TIDAK pada bias, sink,
//            atau parameter token-shift (praktik standar AdamW).
//
// -----------------------------------------------------------------------------
//  M7 — TOKEN-SHIFT (opsional, default OFF)
// -----------------------------------------------------------------------------
//   μ_d = sigmoid(θ_d), init μ = 0.9
//   y_t = μ ⊙ x_t + (1-μ) ⊙ x_{t-1}     (x_{-1} = 0)
//   dL/dx_s = μ ⊙ gy_s + (1-μ) ⊙ gy_{s+1}
//   dL/dθ_d = [Σ_t gy_td (x_td - x_{t-1,d})] * μ_d (1-μ_d)
//   Bila dipasang, HANYA masukan proyeksi Q/K/V yang di-shift; gate & forget
//   tetap membaca x asli agar sinyal posisi tidak kabur.
//
// =============================================================================
//  §3  INVARIAN NUMERIK (dijamin by construction, bukan by guard)
// =============================================================================
//   I1. |cap(raw)| < C = 30           dan  D ∈ [-30, 0]
//       ⇒ s ∈ (-60, 30] SELALU. Karena baris kausal selalu memuat j=i dengan
//       D=0, maka max_j s_ij >= -30, sehingga eksponen softmax >= -90 dan
//       exp tidak pernah overflow. Hard clamp ±60 lama jadi TIDAK DIPERLUKAN
//       pada mode modern (dan static_assert menegakkannya di compile time).
//   I2. Z_i >= 1 selalu (suku maksimum menyumbang exp(0)=1) ⇒ tidak ada
//       pembagian nol, tidak perlu guard `sum < 1e-30`.
//   I3. Σ_j a_ij + a_sink = 1 (hingga presisi float) ⇒ rekonstruksi a_sink sah.
//   I4. log-sigmoid memakai cabang stabil: x>=0 → -log1p(exp(-x)),
//       x<0 → x - log1p(exp(x)). Tidak ada exp positif dari argumen positif.
//   I5. Semua gradien melewati skrining finite & |g| < 1e30 sebelum menyentuh
//       momentum; momentum yang terlanjur non-finite di-reset ke 0.
//   I6. lr <= 0 ⇒ TIDAK ADA mutasi state sama sekali (dipakai selftest &
//       menjamin evaluasi finite-difference tidak merusak model).
//   I7. Semua akumulasi gx memakai bobot lama (K6).
//
// =============================================================================
//  §4  INTERAKSI DENGAN PIPELINE & BLOK LAIN
// =============================================================================
//  ALUR FORWARD SATU BLOK (yang BARU ditandai [+]):
//
//    x  ──► RMSNorm(ln1) ──► n1
//                            │
//                            ├─[+] kit.prepare(n1)
//                            │      • salin n1 ke cache internal
//                            │      • hitung z_f, c (forget cumsum)     [M3]
//                            │      • hitung g (gate)                   [M4]
//                            │      • (opsional) token-shift → xp       [M7]
//                            │      • kembalikan xp (input proyeksi)
//                            │
//                            ├─ q_proj/k_proj/v_proj (xp)   [TETAP]
//                            ├─ apply_rope                  [TETAP]
//                            ├─ _qk_norm_fwd (per head)     [TETAP]
//                            │
//                            ├─[+] kit.scores(q,k) → aw
//                            │      • raw = qk/√dh
//                            │      • soft-cap                            [M1]
//                            │      • + D_ij (sink-exempt)                [M3]
//                            │      • softmax + logit sink λ_h            [M2]
//                            │
//                            ├─ ao = Σ a·v                  [TETAP]
//                            ├─[+] kit.gate_apply(ao) → ao~ [M4]
//                            └─ out_proj(ao~)               [TETAP]
//         ──► res = x + attn_scale ⊙ out    (LayerScale)    [TETAP]
//         ──► RMSNorm(ln2) → SwiGLU FFN → out = res + ffn_scale ⊙ fo [TETAP]
//
//    final_ln → lm_head → [+] LogitGuard::forward (cap)      [M5]
//                       → role_head (TIDAK dicap, 13 kelas, bounded)
//
//  ALUR BACKWARD SATU BLOK (urutan WAJIB):
//    1. kit.prepare(n1)                       (recompute cache, sama spt host)
//    2. recompute q,k,v + rope + qknorm + ao
//    3. ao~ = kit.gate_apply(ao)
//    4. out_proj.backward(ao~, go → g_ao~)
//    5. kit.begin_backward(L)                 (nol-kan dc, dsink, gx)
//    6. kit.gate_backward(ao, g_ao~ → g_ao)   [+gx gate]
//    7. kit.backward_scores(q,k,v,aw,g_ao → dq,dk,dv; isi dc & dsink)
//    8. kit.finish_decay_sink(L, lr)          [+gx forget, update λ_h]
//    9. _qk_norm_bwd(dq,dk) → _rope_inv → q/k/v_proj.backward → gx_qkv
//   10. kit.shift_backward(gx_qkv, L, lr)     [un-shift, +gx]
//   11. gi = kit.grad()
//         ──► ln1.backward, LayerScale Adam, dst.          [TETAP]
//
//  INTERAKSI DENGAN KOMPONEN LAMA (analisis, bukan asumsi):
//   • QK-Norm  : tetap membatasi arah q,k; soft-cap sekarang membatasi
//              MAGNITUDO skor meski gamma melayang ke GAMMA_MAX=5. Gradien
//              gamma jadi lebih landai (dilewati tanh) → drift gamma melambat.
//   • RoPE     : tidak disentuh. Decay diterapkan setelah dot-product RoPE,
//              jadi informasi posisi relatif tetap murni dari RoPE.
//   • LayerScale: statis per-kanal (berapa besar kontribusi blok secara global)
//              vs gate (kapan informasi boleh lewat, per token per kanal).
//              Keduanya komplementer, bukan redundan. Gain awal = 1.0 × 0.1.
//   • Sink data (2 token pertama di sliding window) vs sink logit (M2):
//              sink data = "jangkar isi" yang selalu boleh dilihat;
//              sink logit = "opsi tidak melihat apa pun". Berbeda fungsi.
//              Keduanya memakai pengecualian posisi yang sama (S=2) sehingga
//              filosofi jendela Anda konsisten di seluruh mekanisme.
//   • Role-head: tidak diubah. Ia membaca hidden state yang kini lebih bersih
//              dari noise atensi → label posisi (2,3,...) lebih mudah dipisahkan.
//   • spok_generate: konteks dipotong `ctx.erase(begin()+2)`; karena tidak ada
//              KV-cache, cumsum decay dihitung ulang tiap langkah atas jendela
//              aktif — persis seperti saat training. Tidak ada train/infer gap.
//   • Wrong-sample oversampling 2× LR & cosine restart: tidak disentuh. Modul
//              baru menerima lr yang sama dari host, jadi jadwal tetap satu sumber.
//   • params_healthy / snapshot: kit ikut diperiksa & ikut diserialisasi,
//              sehingga guard [DEF-8] tetap menutup seluruh parameter.
//
// =============================================================================
//  §5  PETA INTEGRASI KE spok_xnor.cpp (anchor)
// =============================================================================
//  Nomor baris presisi akan diberikan bersama FILE PENUH spok_xnor.cpp pada
//  langkah berikutnya (menyisipkan include menggeser SEMUA baris di bawahnya,
//  jadi daftar baris yang akurat hanya valid terhadap file hasil akhir).
//  Daftar anchor berikut adalah kontrak integrasi yang dipakai file penuh itu:
//
//   A01. setelah  #include "spok_config.h"
//        → tambah  #include "spok_modern.h"
//   A02. struct MultiHeadAttention, daftar anggota
//        → tambah  mutable modern::AttentionKit kit;
//        (mutable WAJIB: forward host ber-kualifikasi const)
//   A03. MultiHeadAttention::init, akhir fungsi
//        → tambah  kit.init(d, heads, rng);
//   A04. MultiHeadAttention::forward
//        → ganti blok skor+softmax+out_proj dengan alur §4 (prepare/scores/gate)
//   A05. MultiHeadAttention::backward
//        → ganti dengan urutan 11 langkah §4
//   A06. TransformerModel::forward, setelah lm_head.forward
//        → modern::LogitGuard::forward(&logits[t*vocab_size], vocab_size);
//   A07. TransformerModel::backward, sebelum lm_head.backward per token
//        → recompute raw logits lalu LogitGuard::backward_from_raw(raw, cd_row,
//          V, 1.0f/seq_len)
//   A08. sequence_loss, di dalam loop t
//        → loss += modern::LogitGuard::loss_add(row, V);
//   A09. TransformerModel::params_healthy, di dalam loop blok
//        → if (!B.attn.kit.healthy()) return false;
//   A10. write_core / load_core
//        → sisipkan export_params / import_params kit pada posisi yang sama
//          di kedua fungsi (setelah ffn_scale), + tulis/cek MODERN_BIN_TAG,
//          + BIN_VERSION 9 → 10
//   A11. snapshot_save / snapshot_load
//        → ikutkan parameter kit (urutan identik dengan write_core)
//   A12. spok_init (native main)
//        → panggil modern::selftest(false) sekali; bila gagal, cetak peringatan
//          (tidak membatalkan training, hanya diagnostik)
//   A13. spok_config.h
//        → blok konstanta §8 + BIN_VERSION = 10
//
// =============================================================================
//  §6  SERIALISASI BINER
// =============================================================================
//  Urutan parameter kit per blok (FIXED, tidak boleh diubah tanpa naik versi):
//     1. forget.w   [heads * dim]
//     2. forget.b   [heads]
//     3. gate.w     [dim * dim]
//     4. gate.b     [dim]
//     5. sink       [heads]
//     6. shift.th   [dim]
//  Total per blok (DIM=64, H=4): 256 + 4 + 4096 + 64 + 4 + 64 = 4488 float.
//  8 blok = 35904 float = 143616 byte (≈140 KB), ±10% dari bobot v5.0.
//  Momentum (m/v) TIDAK diserialisasi — konsisten dengan kebijakan v5.0.
//  Setelah import, μ token-shift dihitung ulang dari θ (tidak disimpan terpisah).
//
// =============================================================================
//  §7  KOMPLEKSITAS
// =============================================================================
//  Tambahan MAC per token per blok:
//     forget  d*H      =   256
//     gate    d*d      =  4096
//     shift   2d       =   128   (bila aktif)
//     apply   d        =    64
//     ≈ 4.5K vs ≈41K milik v5.0 (qkvo 16.4K + SwiGLU 24.6K) → +11%.
//  Tambahan transcendental: tanh per pasangan (h,i,j) = H*L*(L+1)/2 = 312 per
//  blok per forward (L=12) → 2496 per forward penuh; dapat diabaikan dibanding
//  3.9 juta MAC yang sudah ada.
//  Memori cache per kit ≈ 8.5K float (34 KB); 8 blok ≈ 272 KB. Tidak ada
//  alokasi di dalam loop token (K5).
//
// =============================================================================
//  §8  KONSTANTA KONFIGURASI
// =============================================================================
//  File ini SELF-CONTAINED: bila spok_config.h belum diubah, seluruh default di
//  bawah dipakai dan proyek tetap terkompilasi. Untuk memindahkan kendali ke
//  spok_config.h, tambahkan di sana:
//        #define SPOK_MODERN_CUSTOM_CONFIG
//  lalu SALIN SELURUH blok konstanta di antara tanda BEGIN/END §11 di bawah.
//  (Blok harus disalin utuh; setengah-setengah = compile error yang disengaja.)
//
// =============================================================================
//  §9  PROSEDUR VERIFIKASI
// =============================================================================
//  modern::selftest(verbose) melakukan central finite-difference atas kode yang
//  SAMA yang dipakai training (bukan salinan rumus), untuk:
//    T1. gradien dq, dk, dv dari jalur skor (menguji M1+M2+M3+softmax sekaligus)
//    T2. gradien dx dari jalur gate + forget (menguji M3 reverse-cumsum & M4)
//    T3. gradien dx & dθ token-shift (M7)
//    T4. gradien logit cap + z-loss (M5, termasuk urutan cap' yang benar)
//  Semua dijalankan dengan lr=0 sehingga tidak ada state yang berubah (I6).
//  Toleransi: |analitik - numerik| / (1 + |analitik|) < 3e-3.
//
//  PROTOKOL A/B YANG DISARANKAN:
//    Baseline : MODERN_ENABLE = false  → jalur legacy direproduksi persis
//               (ALiBi statis, hard clamp ±60, tanpa sink/gate/cap/z-loss).
//    Treat    : MODERN_ENABLE = true
//    Dataset, seed (42), jadwal LR, oversampling 2×, patience: identik.
//    Ukur     : akurasi per-posisi, epoch ke target, loss akhir, dan jumlah
//               kalimat lintas-topik yang bocor saat generasi.
//
// =============================================================================
//  §10 ROLLBACK
// =============================================================================
//   MODERN_ENABLE=false → seluruh modul jadi identity, jalur legacy aktif,
//   parameter tetap dialokasikan (layout bin stabil). Tidak perlu hapus include.
//   Flag per-fitur (FORGET/SINK/HEADGATE/LOGITGUARD/TOKENSHIFT) bisa dimatikan
//   satu per satu untuk mengisolasi kontribusi tiap mekanisme.
// =============================================================================


#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>

#include "spok_config.h"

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

namespace modern {

// =============================================================================
//  11.1  PRIMITIF NUMERIK
// =============================================================================
static constexpr float MBC = 1e-12f;   // floor bias-correction (selaras BC_FLOOR host)

static inline float mclamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Skrining gradien: selaras grad_ok() host, tapi di namespace sendiri (K7).
static inline bool mok(float g) {
    return std::isfinite(g) && std::fabs(g) < 1e30f;
}

// Sigmoid stabil bercabang (tidak pernah exp dari argumen positif besar).
static inline float msigmoid(float x) {
    if (x >= 0.0f) { float z = std::exp(-x); return 1.0f / (1.0f + z); }
    float z = std::exp(x);
    return z / (1.0f + z);
}

// log(sigmoid(x)) stabil — inti dari FoX (M3).
static inline float mlogsig(float x) {
    if (x >= 0.0f) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
}

static inline float mlogit(float p) {
    float pc = mclamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(pc / (1.0f - pc));
}

static inline float msoftcap(float x, float c) { return c * std::tanh(x / c); }

static inline float msoftcap_d(float x, float c) {
    float t = std::tanh(x / c);
    return 1.0f - t * t;
}

static inline bool mfinite_vec(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); i++) if (!std::isfinite(v[i])) return false;
    return true;
}

// =============================================================================
//  11.2  M6 — CAUTIOUS ADAM-atan2-W (decoupled)
// =============================================================================
//  Catatan kontrak:
//   • lr <= 0  → return tanpa mutasi apa pun (I6, dipakai selftest).
//   • gx tidak disentuh di sini; fungsi ini hanya meng-update parameter.
//   • wd dikenakan pada SEMUA elemen tensor yang dipanggil. Karena itu bias
//     dipanggil terpisah dengan wd = 0.
static void adam_tensor(float* p, float* m, float* v, const float* g, int n,
                        float bc1, float bc2, float lr, float wd,
                        float pmin, float pmax)
{
    if (lr <= 0.0f || n <= 0) return;                 // I6

    // Buffer langkah di stack-heap kecil; n maksimum = dim*dim = 4096.
    std::vector<float> u((size_t)n, 0.0f);
    int nvalid = 0, nmask = 0;

    for (int i = 0; i < n; i++) {
        float gg = g[i];
        if (!mok(gg)) { u[i] = 0.0f; continue; }

        m[i] = ADAM_BETA1 * m[i] + (1.0f - ADAM_BETA1) * gg;
        v[i] = ADAM_BETA2 * v[i] + (1.0f - ADAM_BETA2) * gg * gg;

        if (!std::isfinite(m[i]) || !std::isfinite(v[i])) {
            m[i] = 0.0f; v[i] = 0.0f; u[i] = 0.0f; continue;   // I5
        }

        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        if (vh < 0.0f) vh = 0.0f;

        // atan2: tanpa eps, scale-invariant, terbounded ±π (M6).
        float ui = MODERN_ATAN2_SCALE * std::atan2(mh, std::sqrt(vh));
        ui = mclamp(ui, -MODERN_UPDATE_CLIP, MODERN_UPDATE_CLIP);
        u[i] = ui;
        nvalid++;
        if (!MODERN_CAUTIOUS || ui * gg > 0.0f) nmask++;
    }

    float rescale = 1.0f;
    if (MODERN_CAUTIOUS && nmask > 0 && nvalid > 0)
        rescale = (float)nvalid / (float)nmask;

    for (int i = 0; i < n; i++) {
        float step = 0.0f;
        if (mok(g[i])) {
            bool keep = (!MODERN_CAUTIOUS) || (u[i] * g[i] > 0.0f);
            if (keep) step = u[i] * rescale;
        }
        float np = p[i] - lr * step - lr * wd * p[i];   // WD DECOUPLED
        if (!std::isfinite(np)) np = p[i];
        p[i] = mclamp(np, pmin, pmax);
    }
}

// =============================================================================
//  11.3  PROYEKSI KECIL MILIK PAKET (tidak menyentuh Linear host)
// =============================================================================
struct MLinear {
    int in = 0, out = 0;
    std::vector<float> w, b, mw, vw, mb, vb;
    std::vector<float> gw, gb;
    float b1t = 1.0f, b2t = 1.0f;
    bool accumulate_mode = false;   // [FIX] false = single-shot, true = batch

    void init(int i, int o, float wstd, std::mt19937& rng) {
        in = i; out = o;
        w.assign((size_t)i * o, 0.0f);
        if (wstd > 0.0f) {
            std::normal_distribution<float> nd(0.0f, wstd);
            for (size_t k = 0; k < w.size(); k++) w[k] = nd(rng);
        }
        b.assign((size_t)o, 0.0f);
        mw.assign(w.size(), 0.0f); vw.assign(w.size(), 0.0f);
        mb.assign((size_t)o, 0.0f); vb.assign((size_t)o, 0.0f);
        gw.assign(w.size(), 0.0f); gb.assign((size_t)o, 0.0f);
        b1t = 1.0f; b2t = 1.0f;
        accumulate_mode = false;
    }

    void forward(const float* x, float* y) const {
        for (int o = 0; o < out; o++) {
            float s = b[o];
            const float* wr = &w[(size_t)o * in];
            for (int i = 0; i < in; i++) s += wr[i] * x[i];
            y[o] = s;
        }
    }

    // [FIX] Akumulasi gradient saja. Tidak apply Adam (kecuali non-accumulate single-shot).
    void backward(const float* x, const float* gy, float* gx, float lr) {
        if (!accumulate_mode) { reset_accumulator(); }

        // (a) gradien input pakai bobot LAMA (K6)
        for (int o = 0; o < out; o++) {
            float g = gy[o];
            if (!mok(g)) continue;
            gb[o] += g;                              // AKUMULASI
            const float* wr = &w[(size_t)o * in];
            float* gr = &gw[(size_t)o * in];
            for (int i = 0; i < in; i++) {
                if (gx) gx[i] += g * wr[i];
                float grad = g * x[i];
                if (mok(grad)) gr[i] += grad;        // AKUMULASI
            }
        }

        // (b) single-shot: apply langsung, batch: nanti via apply_update
        if (!accumulate_mode) {
            if (lr > 0.0f) apply_internal(lr);
            reset_accumulator();
        }
    }

    // Apply Adam ke gradient yang sudah diakumulasi (untuk batch mode)
    void apply_update(float lr) {
        if (!accumulate_mode || lr <= 0.0f) return;
        apply_internal(lr);
        reset_accumulator();
    }

    void reset_accumulator() {
        std::fill(gw.begin(), gw.end(), 0.0f);
        std::fill(gb.begin(), gb.end(), 0.0f);
    }

    void apply_internal(float lr) {
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, MBC);
        float bc2 = std::max(1.0f - b2t, MBC);
        adam_tensor(w.data(), mw.data(), vw.data(), gw.data(), (int)w.size(),
                    bc1, bc2, lr, MODERN_WD, -MODERN_WEIGHT_CLIP, MODERN_WEIGHT_CLIP);
        adam_tensor(b.data(), mb.data(), vb.data(), gb.data(), out,
                    bc1, bc2, lr, 0.0f, -MODERN_WEIGHT_CLIP, MODERN_WEIGHT_CLIP);
    }

    bool healthy() const {
        return mfinite_vec(w) && mfinite_vec(b) &&
               mfinite_vec(mw) && mfinite_vec(vw) &&
               mfinite_vec(mb) && mfinite_vec(vb);
    }
};
// =============================================================================
//  11.4  M7 — TOKEN-SHIFT (opsional)
// =============================================================================
struct TokenShift {
    int dim = 0;
    std::vector<float> th, mth, vth, mu, gth;
    float b1t = 1.0f, b2t = 1.0f;
    bool accumulate_mode = false;   // [FIX]

    void init(int d) {
        dim = d;
        th.assign((size_t)d, mlogit(MODERN_SHIFT_INIT));
        mth.assign((size_t)d, 0.0f);
        vth.assign((size_t)d, 0.0f);
        mu.assign((size_t)d, MODERN_SHIFT_INIT);
        gth.assign((size_t)d, 0.0f);
        b1t = 1.0f; b2t = 1.0f;
        accumulate_mode = false;
    }

    void refresh_mu() {
        for (int d = 0; d < dim; d++) mu[d] = msigmoid(th[d]);
    }

    void forward(const float* x, float* y, int L) {
        refresh_mu();
        for (int t = 0; t < L; t++) {
            const float* xt = &x[(size_t)t * dim];
            const float* xp = (t > 0) ? &x[(size_t)(t - 1) * dim] : nullptr;
            float* yt = &y[(size_t)t * dim];
            for (int d = 0; d < dim; d++) {
                float prev = xp ? xp[d] : 0.0f;
                yt[d] = mu[d] * xt[d] + (1.0f - mu[d]) * prev;
            }
        }
    }

    // [FIX] Akumulasi saja, apply terpisah
    void backward(const float* x, const float* gy, float* gx, int L, float lr) {
        if (!accumulate_mode) reset_accumulator();
        for (int t = 0; t < L; t++) {
            const float* xt = &x[(size_t)t * dim];
            const float* xp = (t > 0) ? &x[(size_t)(t - 1) * dim] : nullptr;
            const float* gt = &gy[(size_t)t * dim];
            for (int d = 0; d < dim; d++) {
                float prev = xp ? xp[d] : 0.0f;
                gth[d] += gt[d] * (xt[d] - prev);
                if (gx) {
                    gx[(size_t)t * dim + d] += mu[d] * gt[d];
                    if (t > 0) gx[(size_t)(t - 1) * dim + d] += (1.0f - mu[d]) * gt[d];
                }
            }
        }
        for (int d = 0; d < dim; d++) gth[d] *= mu[d] * (1.0f - mu[d]);

        if (!accumulate_mode) {
            if (lr > 0.0f) apply_internal(lr);
            reset_accumulator();
        }
    }

    void apply_update(float lr) {
        if (!accumulate_mode || lr <= 0.0f) return;
        apply_internal(lr);
        reset_accumulator();
    }

    void reset_accumulator() {
        std::fill(gth.begin(), gth.end(), 0.0f);
    }

    void apply_internal(float lr) {
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, MBC);
        float bc2 = std::max(1.0f - b2t, MBC);
        adam_tensor(th.data(), mth.data(), vth.data(), gth.data(), dim,
                    bc1, bc2, lr, 0.0f, -8.0f, 8.0f);
    }

    bool healthy() const {
        return mfinite_vec(th) && mfinite_vec(mth) && mfinite_vec(vth);
    }
};

// =============================================================================
//  11.5  ATTENTION KIT — pemilik M1, M2, M3, M4, M7
// =============================================================================
//  Seluruh matematika skor dipindahkan ke sini agar:
//   (a) host cukup memanggil 6 fungsi, bukan menyisip rumus di banyak tempat;
//   (b) selftest §9 menguji KODE YANG SAMA dengan yang dipakai training.
//
//  URUTAN PEMAKAIAN (wajib, lihat §4):
//    forward : prepare → scores → gate_apply
//    backward: prepare → gate_apply → begin_backward → gate_backward
//              → backward_scores → finish_decay_sink → shift_backward → grad()
struct AttentionKit {
    // --- konfigurasi runtime (turunan konstanta; layout biner tidak berubah) ---
    int  dim = 0, heads = 0, head_dim = 0;
    bool use_forget = false, use_sink = false, use_gate = false;
    bool use_shift = false, use_softcap = false;

    // --- parameter ---
    MLinear   forget;                 // dim -> heads   (M3)
    MLinear   gate;                   // dim -> dim     (M4)
    TokenShift shift;                 // dim            (M7)
    std::vector<float> sink, msink, vsink, gsink;   // heads (M2)
    float sink_b1t = 1.0f, sink_b2t = 1.0f;
    std::vector<float> slope;         // ALiBi legacy per head (fallback)

    // --- cache (dibangun ulang tiap prepare; tidak pernah dibaca lintas sampel) ---
    int L = 0;
    std::vector<float> xin;           // L*dim   salinan masukan asli
    std::vector<float> xshift;        // L*dim   keluaran token-shift
    std::vector<float> zraw;          // heads*L pre-aktivasi forget (belum clamp)
    std::vector<float> csum;          // heads*L cumsum log f
    std::vector<float> gval;          // L*dim   nilai gate
    std::vector<float> dc;            // heads*L akumulator gradien cumsum
    std::vector<float> dsink;         // heads*L akumulator gradien λ
    std::vector<float> gx;            // L*dim   gradien input total milik kit
    std::vector<float> gz_f;          // L*heads scratch
    std::vector<float> gz_g;          // L*dim   scratch
    std::vector<float> ga;            // L       scratch
    std::vector<float> tmpf, tmpg;    // heads / dim scratch proyeksi

    // [FIX] Accumulate mode (batch training support)
    bool accumulate_mode = false;

    void set_accumulate_mode(bool m) {
        accumulate_mode = m;
        forget.accumulate_mode = m;
        gate.accumulate_mode = m;
        shift.accumulate_mode = m;
    }

    // Apply accumulated gradient to all kit params (batch mode)
    void apply_update(float lr) {
        if (!accumulate_mode || lr <= 0.0f) return;
        forget.apply_update(lr);
        gate.apply_update(lr);
        shift.apply_update(lr);
        if (use_sink) {
            sink_b1t *= ADAM_BETA1; sink_b2t *= ADAM_BETA2;
            float bc1 = std::max(1.0f - sink_b1t, MBC);
            float bc2 = std::max(1.0f - sink_b2t, MBC);
            adam_tensor(sink.data(), msink.data(), vsink.data(), gsink.data(), heads,
                        bc1, bc2, lr, 0.0f, -MODERN_SINK_CLAMP, MODERN_SINK_CLAMP);
        }
        std::fill(gsink.begin(), gsink.end(), 0.0f);
    }

    void reset_accumulator() {
        forget.reset_accumulator();
        gate.reset_accumulator();
        shift.reset_accumulator();
        std::fill(gsink.begin(), gsink.end(), 0.0f);
    }

    // -------------------------------------------------------------------------
    void init(int d, int h, std::mt19937& rng) {
        dim = d; heads = h; head_dim = d / h;

        use_forget  = MODERN_ENABLE && MODERN_ENABLE_FORGET;
        use_sink    = MODERN_ENABLE && MODERN_ENABLE_SINK;
        use_gate    = MODERN_ENABLE && MODERN_ENABLE_HEADGATE;
        use_shift   = MODERN_ENABLE && MODERN_ENABLE_TOKENSHIFT;
        use_softcap = MODERN_ENABLE;

        forget.init(d, h, 0.0f, rng);   // W_f = 0  → decay = ALiBi di init
        gate.init(d, d, 0.0f, rng);     // W_g = 0  → gate = 1 di init
        shift.init(d);

        slope.assign((size_t)h, 0.0f);
        for (int hh = 0; hh < h; hh++) {
            float sl = 1.0f / std::pow(2.0f, (float)(hh + 1));   // selaras v5.0
            slope[hh] = sl;
            // b_f = logit(exp(-slope)) ⇒ log f = -slope ⇒ D_ij = slope*(j-i)
            forget.b[hh] = mlogit(std::exp(-sl));
        }

        sink.assign((size_t)h, MODERN_SINK_INIT);
        msink.assign((size_t)h, 0.0f);
        vsink.assign((size_t)h, 0.0f);
        gsink.assign((size_t)h, 0.0f);
        sink_b1t = 1.0f; sink_b2t = 1.0f;

        tmpf.assign((size_t)h, 0.0f);
        tmpg.assign((size_t)d, 0.0f);
    }

    // -------------------------------------------------------------------------
    //  prepare: bangun cache & kembalikan pointer input untuk proyeksi Q/K/V.
    //  Pointer yang dikembalikan valid sampai prepare() berikutnya.
    // -------------------------------------------------------------------------
    const float* prepare(const float* x, int seq) {
        L = seq;
        xin.assign(x, x + (size_t)seq * dim);

        zraw.assign((size_t)heads * seq, 0.0f);
        csum.assign((size_t)heads * seq, 0.0f);

        if (use_forget) {
            for (int t = 0; t < seq; t++) {
                forget.forward(&xin[(size_t)t * dim], tmpf.data());
                for (int h = 0; h < heads; h++) {
                    float z = tmpf[h];
                    zraw[(size_t)h * seq + t] = z;
                    float zc = mclamp(z, -MODERN_FORGET_Z_CLAMP, MODERN_FORGET_Z_CLAMP);
                    float lf = mlogsig(zc);
                    float prev = (t > 0) ? csum[(size_t)h * seq + t - 1] : 0.0f;
                    csum[(size_t)h * seq + t] = prev + lf;
                }
            }
        }

        gval.assign((size_t)seq * dim, 1.0f);
        if (use_gate) {
            for (int t = 0; t < seq; t++) {
                gate.forward(&xin[(size_t)t * dim], tmpg.data());
                for (int d = 0; d < dim; d++)
                    gval[(size_t)t * dim + d] = MODERN_GATE_SCALE * msigmoid(tmpg[d]);
            }
        }

        if (use_shift) {
            xshift.assign((size_t)seq * dim, 0.0f);
            shift.forward(xin.data(), xshift.data(), seq);
            return xshift.data();
        }
        return xin.data();
    }

    // -------------------------------------------------------------------------
    //  scores: raw → soft-cap → bias decay → softmax(+sink).
    //  aw layout: [h][i][j] dengan ukuran heads*seq*seq, j>i diisi 0.
    //  Output aw = PROBABILITAS (sama seperti kontrak v5.0).
    // -------------------------------------------------------------------------
    void scores(const float* q, const float* k, int seq, float invsd, float* aw) const {
        const int hd = head_dim, td = dim, nh = heads;
        const float CAP = MODERN_ATTN_LOGIT_CAP;

        for (int h = 0; h < nh; h++) {
            const size_t base = (size_t)h * seq * seq;
            const float sl = use_sink ? sink[h] : 0.0f;

            for (int i = 0; i < seq; i++) {
                float* row = &aw[base + (size_t)i * seq];
                for (int j = i + 1; j < seq; j++) row[j] = 0.0f;

                const float ci = use_forget ? csum[(size_t)h * seq + i] : 0.0f;
                const float* qi = &q[(size_t)i * td + h * hd];
                float mx = use_sink ? sl : -1e9f;

                for (int j = 0; j <= i; j++) {
                    const float* kj = &k[(size_t)j * td + h * hd];
                    float raw = 0.0f;
                    for (int d = 0; d < hd; d++) raw += qi[d] * kj[d];
                    raw *= invsd;

                    float cr = use_softcap ? msoftcap(raw, CAP) : raw;

                    float bias;
                    if (use_forget) {
                        if (j < MODERN_SINK_TOKENS) bias = 0.0f;
                        else {
                            float df = ci - csum[(size_t)h * seq + j];
                            bias = (df < -MODERN_DECAY_MAX) ? -MODERN_DECAY_MAX : df;
                        }
                    } else {
                        bias = (j < MODERN_SINK_TOKENS) ? 0.0f
                                                        : slope[h] * (float)(j - i);
                    }

                    float s = cr + bias;
                    // Mode legacy: pertahankan pengaman lama persis seperti v5.0.
                    // Mode modern: rentang sudah dijamin I1, clamp tidak diperlukan.
                    if (!use_softcap) s = mclamp(s, -60.0f, 60.0f);

                    row[j] = s;
                    if (s > mx) mx = s;
                }

                // I2: suku maksimum menyumbang exp(0)=1 ⇒ sum >= 1.
                float sum = use_sink ? std::exp(sl - mx) : 0.0f;
                for (int j = 0; j <= i; j++) {
                    float e = std::exp(row[j] - mx);
                    row[j] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                for (int j = 0; j <= i; j++) row[j] *= inv;
            }
        }
    }

    // -------------------------------------------------------------------------
    void gate_apply(const float* ao, float* gated, int seq) const {
        const size_t n = (size_t)seq * dim;
        if (!use_gate) { for (size_t i = 0; i < n; i++) gated[i] = ao[i]; return; }
        for (size_t i = 0; i < n; i++) gated[i] = ao[i] * gval[i];
    }

    // -------------------------------------------------------------------------
    void begin_backward(int seq) {
        dc.assign((size_t)heads * seq, 0.0f);
        dsink.assign((size_t)heads * seq, 0.0f);
        gx.assign((size_t)seq * dim, 0.0f);
    }

    // -------------------------------------------------------------------------
    //  M4 backward. g_ao DITULIS (bukan akumulatif); gx kit diakumulasi.
    // -------------------------------------------------------------------------
    void gate_backward(const float* ao, const float* g_gated, float* g_ao,
                       int seq, float lr) {
        const size_t n = (size_t)seq * dim;
        for (size_t i = 0; i < n; i++) g_ao[i] = g_gated[i] * gval[i];
        if (!use_gate) return;

        gz_g.assign(n, 0.0f);
        for (size_t i = 0; i < n; i++) {
            float g = gval[i];
            float gg = g_gated[i] * ao[i];
            // dg/dz = g * (1 - g/GSCALE)
            gz_g[i] = gg * g * (1.0f - g / MODERN_GATE_SCALE);
        }
        for (int t = 0; t < seq; t++)
            gate.backward(&xin[(size_t)t * dim], &gz_g[(size_t)t * dim],
                          &gx[(size_t)t * dim], lr);
    }

    // -------------------------------------------------------------------------
    //  M1+M2+M3 backward pada level skor.
    //  dq, dk, dv bersifat AKUMULATIF dan harus dinolkan caller.
    //  dc & dsink diisi untuk dipakai finish_decay_sink().
    // -------------------------------------------------------------------------
    void backward_scores(const float* q, const float* k, const float* v,
                         const float* aw, const float* gao, int seq, float invsd,
                         float* dq, float* dk, float* dv)
    {
        const int hd = head_dim, td = dim, nh = heads;
        const float CAP = MODERN_ATTN_LOGIT_CAP;
        ga.assign((size_t)seq, 0.0f);

        for (int h = 0; h < nh; h++) {
            const size_t base = (size_t)h * seq * seq;

            for (int i = 0; i < seq; i++) {
                const float* row = &aw[base + (size_t)i * seq];
                const float* g_i = &gao[(size_t)i * td + h * hd];

                // (1) g_ij, T_i, dan gradien value
                float term = 0.0f, psum = 0.0f;
                for (int j = 0; j <= i; j++) {
                    const float* vj = &v[(size_t)j * td + h * hd];
                    float dot = 0.0f;
                    for (int d = 0; d < hd; d++) dot += g_i[d] * vj[d];
                    ga[j] = dot;
                    float a = row[j];
                    term += a * dot;
                    psum += a;
                    float* dvj = &dv[(size_t)j * td + h * hd];
                    for (int d = 0; d < hd; d++) dvj[d] += a * g_i[d];
                }

                // (2) M2: gradien logit sink (gradien hulu a_sink = 0)
                if (use_sink) {
                    float asink = mclamp(1.0f - psum, 0.0f, 1.0f);
                    dsink[(size_t)h * seq + i] = -asink * term;
                }

                // (3) softmax backward + soft-cap + rute ke decay
                const float ci = use_forget ? csum[(size_t)h * seq + i] : 0.0f;
                const float* qi = &q[(size_t)i * td + h * hd];
                float* dqi = &dq[(size_t)i * td + h * hd];

                for (int j = 0; j <= i; j++) {
                    const float a = row[j];
                    const float ds = a * (ga[j] - term);
                    if (ds == 0.0f) continue;

                    const float* kj = &k[(size_t)j * td + h * hd];
                    float raw = 0.0f;
                    for (int d = 0; d < hd; d++) raw += qi[d] * kj[d];
                    raw *= invsd;

                    float capd = 1.0f, cr = raw;
                    if (use_softcap) {
                        float t = std::tanh(raw / CAP);
                        capd = 1.0f - t * t;
                        cr = CAP * t;
                    }

                    float bias;
                    bool decay_active = false;
                    if (use_forget) {
                        if (j < MODERN_SINK_TOKENS) bias = 0.0f;
                        else {
                            float df = ci - csum[(size_t)h * seq + j];
                            if (df > -MODERN_DECAY_MAX) { bias = df; decay_active = true; }
                            else bias = -MODERN_DECAY_MAX;   // subgradien 0
                        }
                    } else {
                        bias = (j < MODERN_SINK_TOKENS) ? 0.0f
                                                        : slope[h] * (float)(j - i);
                    }

                    if (!use_softcap) {
                        float s = cr + bias;
                        if (s < -60.0f || s > 60.0f) continue;  // turunan clamp = 0
                    }

                    const float dsc = ds * capd * invsd;
                    float* dkj = &dk[(size_t)j * td + h * hd];
                    for (int d = 0; d < hd; d++) {
                        dqi[d] += dsc * kj[d];
                        dkj[d] += dsc * qi[d];
                    }

                    if (use_forget && decay_active) {
                        dc[(size_t)h * seq + i] += ds;
                        dc[(size_t)h * seq + j] -= ds;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    //  M3 (reverse-cumsum → proyeksi forget) + M2 (update λ).
    // -------------------------------------------------------------------------
    void finish_decay_sink(int seq, float lr) {
        if (use_forget) {
            gz_f.assign((size_t)seq * heads, 0.0f);
            for (int h = 0; h < heads; h++) {
                float acc = 0.0f;
                for (int t = seq - 1; t >= 0; t--) {
                    acc += dc[(size_t)h * seq + t];      // reverse cumsum
                    float z = zraw[(size_t)h * seq + t];
                    if (z < -MODERN_FORGET_Z_CLAMP || z > MODERN_FORGET_Z_CLAMP)
                        continue;                        // turunan clamp = 0
                    float f = msigmoid(z);
                    gz_f[(size_t)t * heads + h] = acc * (1.0f - f);
                }
            }
            for (int t = 0; t < seq; t++)
                forget.backward(&xin[(size_t)t * dim], &gz_f[(size_t)t * heads],
                                &gx[(size_t)t * dim], lr);
        }

        if (use_sink) {
            if (!accumulate_mode) std::fill(gsink.begin(), gsink.end(), 0.0f);
            for (int h = 0; h < heads; h++) {
                float s = 0.0f;
                for (int t = 0; t < seq; t++) s += dsink[(size_t)h * seq + t];
                gsink[h] += s;                       // AKUMULASI
            }
            if (!accumulate_mode) {
                if (lr > 0.0f) {
                    sink_b1t *= ADAM_BETA1; sink_b2t *= ADAM_BETA2;
                    float bc1 = std::max(1.0f - sink_b1t, MBC);
                    float bc2 = std::max(1.0f - sink_b2t, MBC);
                    adam_tensor(sink.data(), msink.data(), vsink.data(), gsink.data(), heads,
                                bc1, bc2, lr, 0.0f, -MODERN_SINK_CLAMP, MODERN_SINK_CLAMP);
                }
                std::fill(gsink.begin(), gsink.end(), 0.0f);
            }
        }
    }

    // -------------------------------------------------------------------------
    //  M7: kembalikan gradien dari domain ter-shift ke domain x asli, lalu
    //  tambahkan ke gx kit. Bila shift mati, ini penjumlahan lurus.
    // -------------------------------------------------------------------------
    void shift_backward(const float* gy, int seq, float lr) {
        const size_t n = (size_t)seq * dim;
        if (!use_shift) {
            for (size_t i = 0; i < n; i++) gx[i] += gy[i];
            return;
        }
        shift.backward(xin.data(), gy, gx.data(), seq, lr);
    }

    const float* grad() const { return gx.data(); }

    // -------------------------------------------------------------------------
    //  Serialisasi (urutan FIXED, lihat §6)
    // -------------------------------------------------------------------------
    size_t param_count() const {
        return forget.w.size() + forget.b.size()
             + gate.w.size()   + gate.b.size()
             + sink.size() + shift.th.size();
    }

    void export_params(std::vector<float>& out) const {
        out.insert(out.end(), forget.w.begin(), forget.w.end());
        out.insert(out.end(), forget.b.begin(), forget.b.end());
        out.insert(out.end(), gate.w.begin(),   gate.w.end());
        out.insert(out.end(), gate.b.begin(),   gate.b.end());
        out.insert(out.end(), sink.begin(),     sink.end());
        out.insert(out.end(), shift.th.begin(), shift.th.end());
    }

    bool import_params(const float*& p, const float* e) {
        if ((size_t)(e - p) < param_count()) return false;
        auto pull = [&](std::vector<float>& v) {
            for (size_t i = 0; i < v.size(); i++) v[i] = *p++;
        };
        pull(forget.w); pull(forget.b);
        pull(gate.w);   pull(gate.b);
        pull(sink);     pull(shift.th);
        shift.refresh_mu();
        return healthy();
    }

    bool healthy() const {
        if (!forget.healthy()) return false;
        if (!gate.healthy())   return false;
        if (!shift.healthy())  return false;
        if (!mfinite_vec(sink) || !mfinite_vec(msink) || !mfinite_vec(vsink)) return false;
        return true;
    }
};

// =============================================================================
//  11.6  M5 — LOGIT GUARD (final soft-cap + z-loss)
// =============================================================================
//  Stateless: tidak punya parameter, jadi TIDAK menambah apa pun ke file biner.
struct LogitGuard {

    static bool enabled() { return MODERN_ENABLE && MODERN_ENABLE_LOGITGUARD; }

    // Dipanggil tepat setelah lm_head.forward, in-place, untuk semua path
    // (training, evaluasi, prediksi, generasi) sehingga tidak ada train/infer gap.
    static void forward(float* logits, int n) {
        if (!enabled()) return;
        const float C = MODERN_FINAL_LOGIT_CAP;
        if (C <= 0.0f) return;
        for (int i = 0; i < n; i++) {
            float x = logits[i];
            if (!std::isfinite(x)) continue;
            logits[i] = C * std::tanh(x / C);
        }
    }

    // logsumexp stabil atas logit yang SUDAH dicap.
    static float logsumexp(const float* z, int n) {
        float mx = z[0];
        for (int i = 1; i < n; i++) if (z[i] > mx) mx = z[i];
        double s = 0.0;
        for (int i = 0; i < n; i++) s += std::exp((double)(z[i] - mx));
        if (s <= 0.0) return mx;
        return mx + (float)std::log(s);
    }

    // Kontribusi loss per posisi (caller membagi total dengan L, seperti v5.0).
    static float loss_add(const float* capped, int V) {
        if (!enabled() || MODERN_ZLOSS_WEIGHT <= 0.0f) return 0.0f;
        float lz = logsumexp(capped, V);
        if (!std::isfinite(lz)) return 0.0f;
        return MODERN_ZLOSS_WEIGHT * lz * lz;
    }

    // dl_row = gradien hulu terhadap logit TERCAP (sudah termasuk 1/L dari host).
    // raw    = logit SEBELUM cap (direkomputasi host dari fn yang sama).
    // invL   = 1/L, agar z-loss dirata-rata atas posisi persis seperti CE.
    //
    // PENTING: z-loss adalah fungsi logit tercap, jadi sukunya harus masuk
    // SEBELUM dikalikan cap'(raw). Urutan ini divalidasi oleh selftest T4.
    static void backward_from_raw(const float* raw, float* dl_row, int V, float invL) {
        if (!enabled()) return;
        const float C = MODERN_FINAL_LOGIT_CAP;

        float lz = 0.0f;
        bool do_z = (MODERN_ZLOSS_WEIGHT > 0.0f);

        if (C > 0.0f) {
            // hitung logit tercap untuk logsumexp & softmax
            // (V maksimum = ukuran vocab; buffer ini di luar loop inner-d, jadi wajar)
            std::vector<float> z((size_t)V);
            for (int v = 0; v < V; v++) {
                float r = raw[v];
                z[v] = std::isfinite(r) ? C * std::tanh(r / C) : 0.0f;
            }
            if (do_z) lz = logsumexp(z.data(), V);

            float mx = z[0];
            for (int v = 1; v < V; v++) if (z[v] > mx) mx = z[v];
            double sum = 0.0;
            for (int v = 0; v < V; v++) sum += std::exp((double)(z[v] - mx));
            float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;

            for (int v = 0; v < V; v++) {
                float r = raw[v];
                if (!std::isfinite(r)) { dl_row[v] = 0.0f; continue; }
                float t = std::tanh(r / C);
                float der = 1.0f - t * t;
                float p = std::exp(z[v] - mx) * inv;
                float up = dl_row[v];
                if (do_z) up += 2.0f * MODERN_ZLOSS_WEIGHT * lz * p * invL;
                dl_row[v] = up * der;
            }
        } else {
            if (!do_z) return;
            lz = logsumexp(raw, V);
            float mx = raw[0];
            for (int v = 1; v < V; v++) if (raw[v] > mx) mx = raw[v];
            double sum = 0.0;
            for (int v = 0; v < V; v++) sum += std::exp((double)(raw[v] - mx));
            float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
            for (int v = 0; v < V; v++) {
                float p = std::exp(raw[v] - mx) * inv;
                dl_row[v] += 2.0f * MODERN_ZLOSS_WEIGHT * lz * p * invL;
            }
        }
    }
};

// =============================================================================
//  11.7  §9 — SELF-TEST GRADIEN (finite difference atas kode produksi)
// =============================================================================
//  Dipanggil sekali di spok_init (native). lr = 0 di seluruh pengujian sehingga
//  tidak ada parameter/momentum yang berubah (invarian I6).
static bool selftest(bool verbose = false) {
    const int d = 8, h = 2, Ls = 5, hd = d / h;
    const float invsd = 1.0f / std::sqrt((float)hd);
    const float EPS = 2e-3f;
    const float TOL = 3e-3f;

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    AttentionKit kit;
    kit.init(d, h, rng);

    // Acak parameter supaya yang diuji adalah kasus UMUM, bukan hanya init.
    for (size_t i = 0; i < kit.forget.w.size(); i++) kit.forget.w[i] = 0.15f * nd(rng);
    for (int i = 0; i < h; i++) kit.forget.b[i] += 0.4f * nd(rng);
    for (size_t i = 0; i < kit.gate.w.size(); i++)   kit.gate.w[i]   = 0.15f * nd(rng);
    for (int i = 0; i < d; i++) kit.gate.b[i] = 0.4f * nd(rng);
    for (int i = 0; i < h; i++) kit.sink[i] = 0.5f * nd(rng);
    for (int i = 0; i < d; i++) kit.shift.th[i] += 0.5f * nd(rng);
    kit.shift.refresh_mu();

    std::vector<float> x((size_t)Ls * d), q((size_t)Ls * d), k((size_t)Ls * d);
    std::vector<float> v((size_t)Ls * d), gao((size_t)Ls * d), ggo((size_t)Ls * d);
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = nd(rng); q[i] = nd(rng); k[i] = nd(rng);
        v[i] = nd(rng); gao[i] = nd(rng); ggo[i] = nd(rng);
    }

    std::vector<float> aw((size_t)h * Ls * Ls, 0.0f);
    std::vector<float> ao((size_t)Ls * d, 0.0f);
    std::vector<float> gated((size_t)Ls * d, 0.0f);

    auto build_ao = [&]() {
        kit.scores(q.data(), k.data(), Ls, invsd, aw.data());
        std::fill(ao.begin(), ao.end(), 0.0f);
        for (int hh = 0; hh < h; hh++)
            for (int i = 0; i < Ls; i++)
                for (int j = 0; j <= i; j++) {
                    float a = aw[(size_t)hh * Ls * Ls + (size_t)i * Ls + j];
                    for (int dd = 0; dd < hd; dd++)
                        ao[(size_t)i * d + hh * hd + dd] += a * v[(size_t)j * d + hh * hd + dd];
                }
    };

    auto lossA = [&]() -> double {           // tanpa gate: uji jalur skor
        build_ao();
        double s = 0.0;
        for (size_t i = 0; i < ao.size(); i++) s += (double)gao[i] * ao[i];
        return s;
    };

    auto lossB = [&]() -> double {           // dengan gate: uji jalur x (M3+M4)
        kit.prepare(x.data(), Ls);
        build_ao();
        kit.gate_apply(ao.data(), gated.data(), Ls);
        double s = 0.0;
        for (size_t i = 0; i < gated.size(); i++) s += (double)ggo[i] * gated[i];
        return s;
    };

    int fails = 0, checks = 0;
    auto cmp = [&](const char* tag, int idx, float ana, float num) {
        checks++;
        float err = std::fabs(ana - num) / (1.0f + std::fabs(ana));
        if (!(err < TOL) || !std::isfinite(ana) || !std::isfinite(num)) {
            fails++;
            if (verbose)
                std::printf("[MSP-1][FAIL] %s[%d] ana=%.6f num=%.6f err=%.6f\n",
                            tag, idx, ana, num, err);
        }
    };

    // ---- T1: dq, dk, dv -----------------------------------------------------
    kit.prepare(x.data(), Ls);
    lossA();
    std::vector<float> dq((size_t)Ls * d, 0.0f), dk((size_t)Ls * d, 0.0f), dv((size_t)Ls * d, 0.0f);
    kit.begin_backward(Ls);
    kit.backward_scores(q.data(), k.data(), v.data(), aw.data(), gao.data(),
                        Ls, invsd, dq.data(), dk.data(), dv.data());

    for (size_t e = 0; e < q.size(); e++) {
        float old = q[e];
        q[e] = old + EPS; double lp = lossA();
        q[e] = old - EPS; double lm = lossA();
        q[e] = old;
        cmp("dq", (int)e, dq[e], (float)((lp - lm) / (2.0 * EPS)));
    }
    for (size_t e = 0; e < k.size(); e++) {
        float old = k[e];
        k[e] = old + EPS; double lp = lossA();
        k[e] = old - EPS; double lm = lossA();
        k[e] = old;
        cmp("dk", (int)e, dk[e], (float)((lp - lm) / (2.0 * EPS)));
    }
    for (size_t e = 0; e < v.size(); e++) {
        float old = v[e];
        v[e] = old + EPS; double lp = lossA();
        v[e] = old - EPS; double lm = lossA();
        v[e] = old;
        cmp("dv", (int)e, dv[e], (float)((lp - lm) / (2.0 * EPS)));
    }

    // ---- T2: dx lewat gate + forget -----------------------------------------
    lossB();                                  // menyiapkan cache & aw terbaru
    std::vector<float> g_ao((size_t)Ls * d, 0.0f);
    std::vector<float> dq2((size_t)Ls * d, 0.0f), dk2((size_t)Ls * d, 0.0f), dv2((size_t)Ls * d, 0.0f);
    std::vector<float> zero((size_t)Ls * d, 0.0f);
    kit.begin_backward(Ls);
    kit.gate_backward(ao.data(), ggo.data(), g_ao.data(), Ls, 0.0f);
    kit.backward_scores(q.data(), k.data(), v.data(), aw.data(), g_ao.data(),
                        Ls, invsd, dq2.data(), dk2.data(), dv2.data());
    kit.finish_decay_sink(Ls, 0.0f);
    kit.shift_backward(zero.data(), Ls, 0.0f);   // q,k,v diperlakukan independen
    const float* gxx = kit.grad();

    for (size_t e = 0; e < x.size(); e++) {
        float old = x[e];
        x[e] = old + EPS; double lp = lossB();
        x[e] = old - EPS; double lm = lossB();
        x[e] = old;
        cmp("dx(gate+forget)", (int)e, gxx[e], (float)((lp - lm) / (2.0 * EPS)));
    }

    // ---- T3: token-shift -----------------------------------------------------
    {
        TokenShift ts; ts.init(d);
        for (int i = 0; i < d; i++) ts.th[i] += 0.6f * nd(rng);
        std::vector<float> y((size_t)Ls * d, 0.0f), gy((size_t)Ls * d), gxT((size_t)Ls * d, 0.0f);
        for (size_t i = 0; i < gy.size(); i++) gy[i] = nd(rng);
        auto lossC = [&]() -> double {
            ts.forward(x.data(), y.data(), Ls);
            double s = 0.0;
            for (size_t i = 0; i < y.size(); i++) s += (double)gy[i] * y[i];
            return s;
        };
        lossC();
        ts.backward(x.data(), gy.data(), gxT.data(), Ls, 0.0f);
        for (size_t e = 0; e < x.size(); e++) {
            float old = x[e];
            x[e] = old + EPS; double lp = lossC();
            x[e] = old - EPS; double lm = lossC();
            x[e] = old;
            cmp("dx(shift)", (int)e, gxT[e], (float)((lp - lm) / (2.0 * EPS)));
        }
    }

    // ---- T4: logit cap + z-loss ----------------------------------------------
    if (LogitGuard::enabled()) {
        const int V = 11;
        std::vector<float> raw((size_t)V), w((size_t)V), dl((size_t)V), z((size_t)V);
        for (int i = 0; i < V; i++) { raw[i] = 3.0f * nd(rng); w[i] = nd(rng); }
        auto lossD = [&]() -> double {
            for (int i = 0; i < V; i++) z[i] = raw[i];
            LogitGuard::forward(z.data(), V);
            double s = 0.0;
            for (int i = 0; i < V; i++) s += (double)w[i] * z[i];
            s += (double)LogitGuard::loss_add(z.data(), V);
            return s;
        };
        lossD();
        for (int i = 0; i < V; i++) dl[i] = w[i];
        LogitGuard::backward_from_raw(raw.data(), dl.data(), V, 1.0f);
        for (int e = 0; e < V; e++) {
            float old = raw[e];
            raw[e] = old + EPS; double lp = lossD();
            raw[e] = old - EPS; double lm = lossD();
            raw[e] = old;
            cmp("dlogit(cap+z)", e, dl[e], (float)((lp - lm) / (2.0 * EPS)));
        }
    }

    if (verbose)
        std::printf("[MSP-1] selftest: %d pemeriksaan, %d gagal → %s\n",
                    checks, fails, (fails == 0) ? "OK" : "GAGAL");
    return fails == 0;
}

// =============================================================================
//  11.8  RINGKASAN PARAMETER (untuk diagnostik / dashboard)
// =============================================================================
static size_t params_per_block(int d, int h) {
    return (size_t)d * h + h        // forget
         + (size_t)d * d + d        // gate
         + h                        // sink
         + d;                       // token-shift
}

static size_t params_total(int d, int h, int nb) {
    return params_per_block(d, h) * (size_t)nb;
}

} // namespace modern
// =============================================================================
//  AKHIR FILE spok_modern.h
// =============================================================================
