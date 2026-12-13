#!/bin/bash
set -e
EMXX="${EMXX:-$PREFIX/opt/emscripten/em++}"

# =========================================================
# SPOK v5.0 — OPTION A: LONG-CHAIN + DASHBOARD SERVER
# Dataset paragraf panjang (15-40 kata) + remote stop support
# =========================================================

echo "[*] Building native trainer..."
g++ -O3 -std=c++17 -fopenmp spok_xnor.cpp -o spok_native
echo ""
echo "[*] Membersihkan flag stop lama..."
rm -f stop_training.flag


echo ""
echo "[*] Cleaning stale artifacts (vocab schema + weights + checkpoint)..."
rm -f vocab.json spok_weights.bin spok_ckpt.json


echo ""
echo "[*] Running native accuracy-driven training..."
./spok_native

echo ""
echo "[*] Checking artifacts..."
[ -f vocab.json ]       && echo "    + vocab.json ($(wc -c < vocab.json) bytes)"       || { echo "    ! vocab.json missing"; exit 1; }
[ -f spok_weights.bin ] && echo "    + spok_weights.bin ($(wc -c < spok_weights.bin) bytes)" || { echo "    ! weights missing"; exit 1; }

echo ""
echo "[*] Building WASM..."
"$EMXX" -O3 -std=c++17 spok_xnor.cpp -o spok.js \
  -s WASM=1 \
  -s EXPORTED_FUNCTIONS='["_spok_init","_spok_build_vocab","_spok_vocab_size","_spok_vocab","_spok_maxlen","_spok_nclasses","_spok_hidden","_spok_nlayers","_spok_tokenize","_spok_predict","_spok_get_layer_activations","_spok_evaluate","_spok_train_converge","_spok_export_bin","_spok_import_bin","_spok_load_weights_from_memory","_spok_load_vocab_from_memory","_spok_load_dataset_from_memory","_spok_eos_id","_spok_dataset_size","_spok_generate","_spok_generate_text","_spok_last_roles","_malloc","_free"]' \
  -s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","UTF8ToString","stringToUTF8","lengthBytesUTF8","HEAPU8","HEAP32","HEAPF32"]' \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s MODULARIZE=1 \
  -s EXPORT_NAME='createSpokModule' \
  -s ENVIRONMENT=web

echo ""
echo "[*] Copying to www/ if exists..."
if [ -d www ]; then
  cp -f vocab.json spok_weights.bin spok.js spok.wasm index.html dashboard.html www/ 2>/dev/null || true
  [ -d dashboard ] && cp -R dashboard www/ 2>/dev/null || true
  [ -f dataset.txt ] && cp -f dataset.txt www/ 2>/dev/null || true
  echo "    + copied to www/"
fi

echo ""
echo "[+] Done:"
ls -lh spok.js spok.wasm vocab.json spok_weights.bin 2>/dev/null || true
[ -f dataset.txt ] && ls -lh dataset.txt || true
echo ""
echo "============================================================"
echo "[+] CARA MENJALANKAN DASHBOARD:"
echo "============================================================"
echo ""
echo "  Opsi 1 - Dengan Dashboard Server (recommended):"
echo "    python3 dashboard_server.py"
echo "    Buka browser: http://localhost:8080/dashboard.html"
echo "    (Support remote stop dari dashboard)"
echo ""
echo "  Opsi 2 - HTTP Server biasa (tanpa remote stop):"
echo "    python3 -m http.server 8000"
echo "    Buka browser: http://localhost:8000/dashboard.html"
echo ""
echo "============================================================"

