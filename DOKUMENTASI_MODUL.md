# Dokumentasi Modul SPOK (`spok_xnor/` dan `spok_modern/`)

Dokumen ini menjelaskan fungsi setiap file `.inc`, supaya mudah dicari saat ingin membaca atau mengubah kode.
Jumlah baris adalah jumlah pada ZIP hasil pemecahan.

---

## 1. Gambaran besar

```
spok_config.h            ← semua konstanta (DIM, N_BLOCKS, MAXLEN, MOE_*, GEN_*, MODERN_*)
spok_xnor.cpp            ← pemanggil: hanya #include 22 modul spok_xnor/ berurutan
 └─ spok_xnor/*.inc      ← mesin Transformer (tokenizer, layer, training, C API, main)
spok_modern.h            ← pemanggil: hanya #include 10 modul spok_modern/ berurutan
 └─ spok_modern/*.inc    ← paket "MSP-1": atensi modern, optimizer, logit guard
```

- `spok_xnor.cpp` dan `spok_modern.h` **tidak berisi logika**. Isinya hanya daftar `#include`.
- `spok_xnor/engine_setup_and_tokenizer.inc` meng-include `../spok_config.h` dan `../spok_modern.h`.
  Jadi `spok_modern` ikut masuk ke mesin lewat file itu.
- Semua modul digabung jadi **satu unit kompilasi**. Itu sebabnya **urutan include penting**:
  modul yang dipakai harus sudah didefinisikan di modul sebelumnya.
- Dua target build (lihat `build.sh`): **native** (`g++` → `spok_native`, melatih model) dan **WASM** (Emscripten → `spok.js` + `spok.wasm`, dipakai browser/dashboard).

### Alur data singkat (satu blok Transformer)

```
token → embed + pos_embed
      → [ RMSNorm(ln1) → Atensi (RoPE, QK-Norm, + AttentionKit) → LayerScale → residual
        → RMSNorm(ln2) → FFN (SwiGLU atau MoE) → LayerScale → residual ] × N_BLOCKS
      → final RMSNorm → lm_head → LogitGuard (soft-cap) → logits
                       → role_head (klasifikasi peran posisi kata)
```

---

## 2. `spok_xnor/` — mesin Transformer (22 modul)

Urutan di bawah = urutan include di `spok_xnor.cpp`.

### A. Fondasi dan data

| File | Baris | Fungsi |
|---|---|---|
| `engine_setup_and_tokenizer.inc` | 250 | Pondasi seluruh mesin. Meng-include header standar, `spok_config.h`, dan `spok_modern.h`. Mendefinisikan makro `EXPORT` (khusus Emscripten), makro pengaman layer (`SPOK_GUARD_MSG`, `SPOK_REQUIRE`), `BIN_VERSION_EFFECTIVE`, helper numerik (`clampf`, `stable_sigmoid`, `grad_ok`, `finite_vector`), dan struct **`Tokenizer`** (`add_word`, `build_from_corpus`, `build_from_sentences`, `encode`, `decode`, `tokenize`, `save`/`load` vocab JSON). |
| `dataset.inc` | 147 | Membangun dataset latih. Membaca folder `dataset/*.txt` (`read_dataset_folder`), membersihkan kata (`clean_word`), memecah kalimat, lalu membuat sampel (`build_dataset_from_sentences`). Bila folder kosong, memakai 20 kalimat bawaan (`build_dataset_fallback`). Ada batas keras 500.000 sampel. |

### B. Layer dasar

| File | Baris | Fungsi |
|---|---|---|
| `rmsnorm.inc` | 69 | Layer **RMSNorm** (parameter `gamma`, momentum Adam, akumulasi gradien). |
| `linear.inc` | 112 | Layer **Linear** (bobot + bias, Adam, akumulasi gradien, inisialisasi biasa dan `init_scaled`). Dipakai di hampir semua layer. |
| `dropout.inc` | 45 | Infrastruktur **dropout**: `DropoutMask` dan fungsi `dropout_make_mask`, `dropout_apply_*`, `dropout_forward/backward`. Mask yang sama dipakai di forward dan backward, jadi gradien eksak. |

### C. Atensi dan FFN

| File | Baris | Fungsi |
|---|---|---|
| `multi_head_attention.inc` | 401 | **Multi-head attention**. Berisi `MHAActivations` (cache aktivasi) dan `MultiHeadAttention`: proyeksi Q/K/V, **RoPE** dengan cache, **QK-Norm** per head, causal mask, `forward`, `backward`, `apply_update`. Anggota `kit` (`modern::AttentionKit`) menambah mekanisme dari `spok_modern`. |
| `feed_forward.inc` | 128 | **FFN SwiGLU** (`fc1`, `gate`, `fc2`, aktivasi SiLU). Versi dense (tanpa MoE). |
| `moe_ffn.inc` | 306 | **Mixture-of-Experts**. Mendefinisikan `FFNActivations` (cache FFN bersama dense/MoE) dan `MoEFFN`: router **top-1** dan N expert SwiGLU. Fungsi: `forward_cached`, `forward_no_cache`, `backward`, `apply_update`, `healthy`. |

### D. Blok dan model

| File | Baris | Fungsi |
|---|---|---|
| `transformer_block.inc` | 255 | Satu **blok Transformer**: `ln1` → atensi → LayerScale → residual, lalu `ln2` → FFN/MoE → LayerScale → residual, plus dropout. Berisi `BlockActivations` dan `TransformerBlock` (`init`, `forward`, `backward`, `apply_update`). |
| `transformer_model.inc` | 408 | **Model utuh**. `TrainingCache` (cache seluruh forward untuk backward) dan `TransformerModel`: embedding, posisi, tumpukan blok, final norm, `lm_head`, `role_head`. Fungsi: `init`, `forward`, `backward`, `apply_update`, `params_healthy`. Juga instance global `g_model` dan `count_model_params()`. |
| `moe_anomaly.inc` | 143 | **Pemantau MoE**. Menghitung pemakaian tiap expert per epoch dan mendeteksi anomali: *router collapse*, *dead expert*, *loss spike*, *accuracy regression*, *usage terlalu seragam*. Aktif hanya bila `MOE_ENABLE=true`. |

### E. Loss, penyimpanan, dan konfigurasi runtime

| File | Baris | Fungsi |
|---|---|---|
| `loss_and_training_helpers.inc` | 230 | Pembantu training: `sequence_loss`, `sequence_ce_only`, `train_one` (satu langkah latih), evaluasi (`eval_all`, `eval_range`, `sample_correct`, `predict_ok`), pembagian **train/val** (`split_dataset_idx`), dan loss per epoch. |
| `serialization.inc` | 153 | Baca/tulis bobot ke **file biner** (`write_core`, `load_core`), termasuk parameter `AttentionKit`. Menjaga kompatibilitas versi biner. |
| `training_snapshot.inc` | 110 | **Snapshot bobot di memori**: `snapshot_save`, `snapshot_load`, `snapshot_expected_size`. |
| `sampling_configuration.inc` | 27 | `SamplingConfig`: pengaturan sampling saat generate (top-p, top-k, temperature, repetition penalty, panjang min/maks, confidence minimum). Nilai awal dari konstanta `GEN_*` di `spok_config.h`, bisa diubah saat runtime. |

### F. Antarmuka luar dan inferensi

| File | Baris | Fungsi |
|---|---|---|
| `c_api_initialization.inc` | 151 | **C API** (`extern "C"`) yang dipanggil dari JavaScript/WASM: `spok_init`, `spok_build_vocab`, info model (`spok_vocab_size`, `spok_hidden`, `spok_nlayers`, `spok_total_params`, dll.), `spok_set_sampling*`, `spok_tokenize`, `spok_predict`, `spok_last_roles`, serta info verifikasi/MoE/modern. |
| `generation.inc` | 316 | **Generasi teks**: `spok_generate` (dengan top-p opsional), `spok_generate_text`, aktivasi layer untuk dashboard, `spok_evaluate`, `spok_perplexity`, `spok_layer_selftest`, ekspor/impor bobot (`spok_export_bin`, `spok_import_bin`), dan muat bobot/vocab/dataset dari memori (untuk WASM). |
| `kv_cache.inc` | 366 | **Inferensi autoregresif dengan KV cache**: `KVCacheLayer`, `KVCache`, `kv_forward_one_token`, dan `spok_generate_kv`. Mencakup mekanisme M1–M4 dari `spok_modern`. |

### G. Pelatihan dan program utama

| File | Baris | Fungsi |
|---|---|---|
| `training_statistics.inc` | 146 | Statistik latih: `EpochStat`, `g_stats_history`, penentuan status (`compute_status`), pengecekan flag stop (`stop_training.flag`), dan penulisan `training_stats.json` untuk dashboard. |
| `checkpoint.inc` | 384 | **Ctrl+C handler** dan metadata checkpoint (`spok_ckpt.json`): `CheckpointMeta`, `write/read_checkpoint_meta`, ringkasan riwayat MoE. Dipakai untuk fitur `--resume`. |
| `training_loop.inc` | 334 | **Loop latih**: `spok_train_converge(target_acc, max_epochs, start_epoch)` melatih sampai akurasi target tercapai atau epoch habis, mendukung resume. |
| `native_entrypoint.inc` | 222 | **`main()`** untuk build native (tidak dikompilasi di WASM). Opsi CLI: `--resume`/`-r`, `--target`, `--max-epochs`, `--help`. Menjalankan init, training, demo generate, dan tes verifikasi. |

---

## 3. `spok_modern/` — paket MSP-1 (10 modul kode)

Paket ini menambah **stabilitas dan selektivitas atensi** ke mesin. Semua simbolnya ada di `namespace modern`.
Folder ini hanya berisi modul **kode** (total 1069 baris). Modul yang hanya berisi komentar penjelasan desain
(matematika, riset, kontrak keamanan, dan sebagainya) sudah dihapus.

Ringkasan mekanismenya:

| Kode | Mekanisme |
|---|---|
| M1 | Soft-cap logit atensi (`C·tanh(s/C)`) menggantikan hard clamp |
| M2 | Attention sink yang bisa dipelajari (head boleh "tidak melihat apa pun") |
| M3 | Forget gate (gaya FoX) menggantikan decay ALiBi yang buta isi |
| M4 | Gated attention per head setelah SDPA |
| M5 | Soft-cap logit akhir + z-loss |
| M6 | Optimizer Cautious Adam-atan2 dengan weight decay terpisah (AdamW) |
| M7 | Token-shift (opsional, default mati) |

Urutan di bawah = urutan include di `spok_modern.h`.

| File | Baris | Fungsi |
|---|---|---|
| `includes_and_dependencies.inc` | 9 | Meng-include header standar dan `../spok_config.h`. |
| `configuration_constants_block.inc` | 54 | Blok konstanta `MODERN_*` (saklar `MODERN_ENABLE`, `..._FORGET`, `..._SINK`, `..._HEADGATE`, `..._LOGITGUARD`, `..._TOKENSHIFT`, batas cap, nilai awal, parameter optimizer, `MODERN_BIN_TAG`) dan `static_assert` pengaman. Bisa dinonaktifkan dengan `SPOK_MODERN_CUSTOM_CONFIG` bila konstanta dipindah ke `spok_config.h`. |
| `numeric_primitives.inc` | 46 | **Membuka `namespace modern {`.** Helper numerik: `mclamp`, `mok`, `msigmoid`, `mlogsig`, `mlogit`, `msoftcap`, `msoftcap_d`, `mfinite_vec`. |
| `cautious_adam_atan2.inc` | 57 | **M6**: fungsi `adam_tensor`, yaitu update Adam-atan2 dengan masking "cautious" dan weight decay terpisah. |
| `small_linear_projection.inc` | 87 | `MLinear`: proyeksi linear kecil milik paket (terpisah dari `Linear` milik host). Dipakai oleh forget gate dan head gate. |
| `token_shift.inc` | 84 | **M7**: `TokenShift`, pencampuran kausal dengan token sebelumnya (opsional). |
| `attention_kit.inc` | 438 | Inti paket: **`AttentionKit`**, pemilik M1–M4 dan M7. Fungsi: `init`, `scores` (soft-cap, forget decay, sink, softmax), `gate_apply`, `begin_backward`, `gate_backward`, `backward_scores`, `finish_decay_sink`, `shift_backward`, `apply_update`, `export_params`/`import_params`, `healthy`. |
| `logit_guard.inc` | 94 | **M5**: `LogitGuard`, soft-cap logit akhir, `loss_add` (z-loss), dan `backward_from_raw`. Tidak punya parameter, jadi tidak menambah ukuran file biner. |
| `gradient_selftest.inc` | 182 | `selftest()`: uji gradien finite-difference atas kode produksi. Dipanggil dari `spok_modern_selftest` di C API. |
| `parameter_summary.inc` | 18 | `params_per_block` dan `params_total` untuk diagnostik. **Menutup `namespace modern`** (`}`). |

---

## 4. Catatan penting saat mengedit

- **Jangan ubah urutan `#include`** di `spok_xnor.cpp` dan `spok_modern.h`. Modul berikutnya bergantung pada definisi modul sebelumnya.
- **`namespace modern`** dibuka di `numeric_primitives.inc` dan ditutup di `parameter_summary.inc`. Modul di antaranya tidak boleh dipindah ke luar rentang itu.
- Mengubah ukuran model atau jumlah blok: ubah di **`spok_config.h`**, bukan di modul.
- Mengubah format biner bobot: ubah `serialization.inc`, `training_snapshot.inc`, dan `BIN_VERSION` di `spok_config.h`. Urutan parameter `AttentionKit` ditentukan oleh `export_params`/`import_params` di `attention_kit.inc`.

## 5. Mau mengubah sesuatu, buka file mana?

| Tujuan | File |
|---|---|
| Cara kata dipecah / vocab | `engine_setup_and_tokenizer.inc` |
| Dataset dibaca dan dibersihkan | `dataset.inc` |
| Rumus atensi, RoPE, QK-Norm | `multi_head_attention.inc` |
| Soft-cap, sink, forget gate, gated attention | `spok_modern/attention_kit.inc` |
| FFN dense / MoE | `feed_forward.inc` / `moe_ffn.inc` |
| Struktur satu blok | `transformer_block.inc` |
| Struktur model utuh (embedding, head) | `transformer_model.inc` |
| Rumus loss / langkah latih | `loss_and_training_helpers.inc` |
| Optimizer | `spok_modern/cautious_adam_atan2.inc` (M6), `linear.inc`, `rmsnorm.inc` |
| Jadwal epoch, target akurasi | `training_loop.inc` |
| Resume / Ctrl+C / checkpoint | `checkpoint.inc` |
| Opsi command-line | `native_entrypoint.inc` |
| Pengaturan generate (top-p, temperature) | `sampling_configuration.inc`, `generation.inc` |
| Generate cepat dengan KV cache | `kv_cache.inc` |
| Fungsi yang bisa dipanggil dari JS/WASM | `c_api_initialization.inc`, `generation.inc` |
| Bobot dan format file `.bin` | `serialization.inc` |
| Data untuk dashboard (`training_stats.json`) | `training_statistics.inc` |
| Mematikan fitur modern satu per satu | `spok_modern/configuration_constants_block.inc` |
