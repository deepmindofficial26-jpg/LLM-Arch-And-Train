import re

file_masuk = "ind_news_2024_10K-sentences.txt"
file_keluar = "dataset_bersih.txt"

with open(file_masuk, "r", encoding="utf-8") as f_in, open(file_keluar, "w", encoding="utf-8") as f_out:
    # Lewati baris nomor 1
    next(f_in, None)
    
    for baris in f_in:
        # 1. Hapus nomor urut dan tab di awal baris (misal: "2\t")
        kalimat = re.sub(r'^\d+\t+', '', baris)
        
        # 2. Hapus semua variasi tanda kutip (“ ” " ‘ ’)
        kalimat = re.sub(r'[“”"‘’]', '', kalimat)
        
        # 3. Rapikan spasi berlebih di awal/akhir dan simpan jika tidak kosong
        kalimat = kalimat.strip()
        if kalimat:
            f_out.write(kalimat + "\n")

print("Selesai! Hasil tersimpan di:", file_keluar)

