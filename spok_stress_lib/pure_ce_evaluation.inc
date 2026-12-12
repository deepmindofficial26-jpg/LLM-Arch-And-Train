// =============================================================================
//  [STE-3 §3.4] Evaluator Prakiraan — CE MURNI atas logit tercap.
//  TANPA label smoothing, TANPA role loss, TANPA z-loss. Beda tegas dari
//  probe_objective() (mereplikasi objektif latih) dan dari sequence_loss().
//  Tiga metrik direkam bersama agar emergence bisa DIUJI, bukan diasumsikan:
//    ce       (halus)  — target fit hukum skala
//    p_target (halus)  — massa probabilitas pada token benar
//    acc      (diskontinu, argmax) — bila melompat tanpa lutut ce = artefak
//  Varian _all dan _win dipisah; _win mengikuti definisi acc_window (K6).
