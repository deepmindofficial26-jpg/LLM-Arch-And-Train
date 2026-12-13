import re
from pathlib import Path


def bersihkan_teks(teks: str) -> str:
    """Menghapus angka dan simbol, menyisakan huruf dan spasi."""
    # Hapus angka (0-9) dan karakter selain huruf serta spasi
    teks_tanpa_angka = re.sub(r"\d+", "", teks)
    teks_bersih = re.sub(r"[^a-zA-Z\s]", "", teks_tanpa_angka)

    # Rapikan spasi berlebih pada tiap baris
    baris_bersih = [
        " ".join(baris.split())
        for baris in teks_bersih.splitlines()
        if baris.strip()
    ]
    return "\n".join(baris_bersih)


def main():
    input_path_str = input("Masukkan nama/path file target (contoh: data_kotor.txt): ").strip()
    output_path_str = input("Masukkan nama/path file baru (contoh: data_bersih.txt): ").strip()

    input_path = Path(input_path_str)
    output_path = Path(output_path_str)

    if not input_path.exists():
        print(f"Error: File '{input_path}' tidak ditemukan.")
        return

    try:
        konten_asli = input_path.read_text(encoding="utf-8")
        konten_bersih = bersihkan_teks(konten_asli)
        output_path.write_text(konten_bersih, encoding="utf-8")
        print(f"Berhasil! Dataset bersih disimpan ke '{output_path}'.")
    except Exception as e:
        print(f"Terjadi kesalahan saat memproses file: {e}")


if __name__ == "__main__":
    main()
