"""Validasi input pengguna sebelum diproses oleh parser dan SymPy."""

import re
from typing import Optional, Tuple

# Pola karakter yang diizinkan untuk ekspresi matematika
_KARAKTER_AMAN_RE = re.compile(
    r"^[a-zA-Z0-9_+\-*/^().,\s√π∞×·÷−–⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+$"
)

# Kata kunci berbahaya yang tidak boleh muncul dalam input string
_KATA_TERLARANG = (
    "__",
    "import",
    "eval",
    "exec",
    "open",
    "lambda",
    "class",
    "def",
    "os.",
    "sys.",
    "subprocess",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
)

# Nama fungsi matematika yang diizinkan (huruf kecil)
_FUNGSI_DIIZINKAN = {
    "sin",
    "cos",
    "tan",
    "tg",
    "cot",
    "ctg",
    "sec",
    "csc",
    "cosec",
    "sqrt",
    "akar",
    "cbrt",
    "nroot",
    "abs",
}

# Fungsi yang menerima lebih dari satu argumen dan memakai koma sebagai pemisah.
_FUNGSI_BANYAK_ARG = ("nroot",)


def koma_arg_fungsi(teks: str) -> set:
    """Mengembalikan indeks koma yang berfungsi sebagai pemisah argumen fungsi.

    Koma desimal Indonesia (mis. ``0,5``) tidak dianggap pemisah. Koma pemisah
    argumen hanya dilindungi di dalam pemanggilan fungsi multi-argumen seperti
    ``nroot(x, 3)``.
    """
    dilindungi = set()
    rendah = teks.lower()
    for nama in _FUNGSI_BANYAK_ARG:
        for cocok in re.finditer(rf"(?<![a-z]){re.escape(nama)}\s*\(", rendah):
            buka = cocok.end() - 1
            kedalaman = 0
            koma = []
            for i in range(buka, len(rendah)):
                ch = rendah[i]
                if ch == "(":
                    kedalaman += 1
                elif ch == ")":
                    kedalaman -= 1
                    if kedalaman == 0:
                        break
                elif ch == "," and kedalaman == 1:
                    koma.append(i)
            if len(koma) != 1:
                continue
            dilindungi.add(koma[0])
    return dilindungi


def ganti_koma_desimal(teks: str) -> str:
    """Mengubah koma desimal Indonesia menjadi titik tanpa merusak argumen fungsi."""
    dilindungi = koma_arg_fungsi(teks)
    karakter = list(teks)
    for i in range(1, len(karakter) - 1):
        if (
            karakter[i] == ","
            and i not in dilindungi
            and karakter[i - 1].isdigit()
            and karakter[i + 1].isdigit()
        ):
            karakter[i] = "."
    return "".join(karakter)

# Token nilai pendekatan yang valid untuk limit tak hingga
_TOKEN_TAK_HINGGA_POSITIF = {
    "oo",
    "+oo",
    "inf",
    "+inf",
    "∞",
    "+∞",
    "takhingga",
    "+takhingga",
    "infinity",
    "+infinity",
}
_TOKEN_TAK_HINGGA_NEGATIF = {
    "-oo",
    "-inf",
    "-∞",
    "-takhingga",
    "-infinity",
}

# Variabel huruf tunggal yang aman (menghindari 'e' agar tidak bentrok dengan bilangan Euler)
VARIABEL_DIIZINKAN = {"x", "y", "z", "t", "n", "u", "h", "a"}


def _cek_kurung_seimbang(teks: str) -> bool:
    """Memastikan setiap '(' memiliki pasangan ')' secara berurutan."""
    saldo = 0
    for ch in teks:
        if ch == "(":
            saldo += 1
        elif ch == ")":
            saldo -= 1
            if saldo < 0:
                return False
    return saldo == 0


def _cek_keamanan_dasar(teks: str) -> Tuple[bool, Optional[str]]:
    """Menolak kata kunci berbahaya atau karakter di luar notasi matematika."""
    teks_kecil = teks.lower()
    for kata in _KATA_TERLARANG:
        if kata in teks_kecil:
            return False, f"Input mengandung kata kunci yang tidak diizinkan: '{kata}'."

    if not _KARAKTER_AMAN_RE.match(teks):
        return (
            False,
            "Input mengandung karakter yang tidak valid. Gunakan huruf, angka, "
            "operator (+, -, *, /, ^), tanda kurung (), √, π, atau ∞.",
        )

    if not _cek_kurung_seimbang(teks):
        return False, "Tanda kurung tidak seimbang. Periksa kembali pasangan '(' dan ')'."

    if re.search(r"\(\s*\)", teks):
        return False, "Terdapat tanda kurung kosong '()'. Isi ekspresi di dalamnya."

    return True, None


def validasi_variabel(variabel: str) -> Tuple[bool, Optional[str]]:
    """Memvalidasi nama variabel limit (contoh: x, t, y)."""
    if not isinstance(variabel, str) or not variabel.strip():
        return False, "Variabel tidak boleh kosong."

    v = variabel.strip()
    if v not in VARIABEL_DIIZINKAN:
        daftar = ", ".join(sorted(VARIABEL_DIIZINKAN))
        return False, f"Variabel '{v}' tidak didukung. Pilih salah satu dari: {daftar}."

    return True, None


def validasi_ekspresi(teks: str, variabel: str = "x") -> Tuple[bool, Optional[str]]:
    """Memvalidasi ekspresi fungsi f(x) sebelum diubah ke objek SymPy."""
    ok_var, err_var = validasi_variabel(variabel)
    if not ok_var:
        return False, err_var

    var_kecil = variabel.strip().lower()

    if not isinstance(teks, str) or not teks.strip():
        return False, "Ekspresi fungsi tidak boleh kosong."

    bersih = teks.strip()
    if len(bersih) > 250:
        return False, "Ekspresi terlalu panjang (maksimal 250 karakter)."

    if re.search(r"\blim\b", bersih, flags=re.IGNORECASE) or "->" in bersih or "→" in bersih:
        return (
            False,
            "Tuliskan hanya fungsi f(x) di kotak ekspresi (tanpa 'lim' atau '->'). "
            "Atur variabel dan nilai pendekatan di bagian 'lim' di sebelah kiri.",
        )

    ok_aman, err_aman = _cek_keamanan_dasar(bersih)
    if not ok_aman:
        return False, err_aman

    # Tolak koma selain pemisah desimal atau argumen fungsi bervariasi (nroot)
    dilindungi = koma_arg_fungsi(bersih)
    bersih_desimal = ganti_koma_desimal(bersih)
    for i, ch in enumerate(bersih_desimal):
        if ch == "," and i not in dilindungi:
            return False, (
                "Tanda koma hanya digunakan untuk desimal (contoh: 0,5) "
                "atau pemisah argumen pada nroot(...)."
            )

    # Tolak format desimal ganda (1.2.3) atau titik berdiri sendiri
    if re.search(r"\d+\.\d+\.\d+", bersih_desimal):
        return False, "Format bilangan desimal tidak valid (terdapat lebih dari satu titik)."
    if re.search(r"(?<!\d)\.(?!\d)", bersih_desimal):
        return False, "Penulisan titik desimal tidak valid. Contoh yang benar: 0.5 atau 0,5."

    tanpa_spasi = re.sub(r"\s+", "", bersih_desimal)
    if re.search(r"(\+{2,}|/{2,}|\^{2,}|\*{3,}|×{2,}|÷{2,})", tanpa_spasi):
        return False, "Terdapat operator berurutan yang tidak valid (contoh: '++', '//', '^^')."

    # Ubah '**' menjadi '^' sementara agar pangkat '**' yang sah tetap diizinkan
    cek_op = tanpa_spasi.replace("**", "^")
    if re.search(r"([+\-−–*/×÷^][*/×÷^])|(\([*/×÷^])", cek_op):
        return False, "Susunan operator tidak valid. Periksa tanda '+', '-', '*', '/', atau '^'."

    if re.match(r"^[*/^×÷]", tanpa_spasi):
        return False, "Ekspresi tidak boleh diawali operator '*', '/', atau '^'."
    if re.search(r"[+\-*/^×÷−–]$", tanpa_spasi):
        return False, "Ekspresi tidak boleh diakhiri operator matematika."

    # Tolak kata yang bukan fungsi/konstanta matematika yang dikenali
    kata_ditemukan = re.findall(r"[a-zA-Z]+", bersih_desimal.lower())
    konstanta_dikenal = {"pi", "oo", "inf", "sqrt", "akar", var_kecil}
    for kata in kata_ditemukan:
        if kata == "e":
            return (
                False,
                "Konstanta e dan fungsi logaritma/eksponensial tidak didukung pada materi limit ini. "
                f"Gunakan fungsi seperti sin({var_kecil}), cos({var_kecil}), tan({var_kecil}), "
                f"atau sqrt({var_kecil}).",
            )
        if kata in _FUNGSI_DIIZINKAN or kata in konstanta_dikenal:
            continue
        if any(kata == f + var_kecil for f in _FUNGSI_DIIZINKAN):
            continue
        if len(kata) >= 2:
            return (
                False,
                f"Kata atau fungsi '{kata}' tidak dikenali. Gunakan fungsi standar seperti "
                f"sin({var_kecil}), cos({var_kecil}), tan({var_kecil}), atau sqrt({var_kecil}).",
            )

    return True, None


def validasi_pendekatan(nilai: str, mode: str = "trigonometri") -> Tuple[bool, Optional[str]]:
    """Memvalidasi nilai pendekatan c pada lim (x -> c).

    Args:
        nilai: Input seperti '0', 'pi/2', 'oo', '-inf', atau 'tak hingga'.
        mode: 'tak_hingga' atau 'trigonometri'.
    """
    if not isinstance(nilai, str) or not nilai.strip():
        return False, "Nilai pendekatan limit tidak boleh kosong."

    bersih = nilai.strip()
    if len(bersih) > 100:
        return False, "Nilai pendekatan terlalu panjang (maksimal 100 karakter)."
    token = re.sub(r"\s+", "", bersih.lower())

    if mode == "tak_hingga":
        if token in _TOKEN_TAK_HINGGA_POSITIF or token in _TOKEN_TAK_HINGGA_NEGATIF:
            return True, None
        return (
            False,
            "Untuk limit tak hingga, isi nilai pendekatan dengan 'oo' / 'inf' / '∞' "
            "(tak hingga positif) atau '-oo' / '-inf' / '-∞' (tak hingga negatif).",
        )

    if mode == "trigonometri":
        if token in _TOKEN_TAK_HINGGA_POSITIF or token in _TOKEN_TAK_HINGGA_NEGATIF:
            return True, None
        ok_aman, err_aman = _cek_keamanan_dasar(bersih)
        if not ok_aman:
            return False, f"Nilai pendekatan tidak valid: {err_aman}"
        bersih_desimal = re.sub(r"(?<=\d),(?=\d)", ".", bersih)
        if "," in bersih_desimal or re.search(r"\d+\.\d+\.\d+", bersih_desimal):
            return False, "Format bilangan pada nilai pendekatan tidak valid."
        if re.search(r"(?<!\d)\.(?!\d)", bersih_desimal):
            return False, "Penulisan titik desimal pada nilai pendekatan tidak valid."
        return True, None

    return False, f"Mode validasi '{mode}' tidak dikenali."