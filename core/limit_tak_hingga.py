"""Solver dan generator langkah penyelesaian untuk Limit Fungsi di Tak Hingga."""

import re
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy.calculus.util import AccumBounds

from .parser import parse_ekspresi, parse_nilai_pendekatan
from .tampilan_input import buat_soal_latex_asli


def _di_luar_bilangan_real(nilai: sp.Expr) -> bool:
    """Mendeteksi hasil limit yang kompleks atau bercabang di luar bilangan real."""
    if getattr(nilai, "has", lambda *_: False)(sp.I):
        return True
    if nilai is sp.oo or nilai is -sp.oo or nilai is sp.zoo or nilai is sp.nan:
        return False
    return getattr(nilai, "is_real", None) is False


def _teks_expr(expr: sp.Expr) -> str:
    """Representasi teks biasa yang mudah dibaca untuk penjelasan langkah."""
    return sp.sstr(expr).replace("**", "^").replace("*", "·")


def _ringkas_penjelasan(teks: str) -> str:
    """Menghapus kalimat pengantar yang berulang agar penjelasan tetap ringkas."""
    hasil = teks or ""
    hasil = re.sub(
        r",?\s*sehingga\s+langkah berikutnya adalah[^.]*\.",
        ".",
        hasil,
        flags=re.IGNORECASE,
    )
    pola = (
        r"\s*Langkah berikutnya adalah[^.]*\.",
        r"\s*Langkah terakhir adalah[^.]*\.",
        r"\s*Semua manipulasi dan substitusi pada langkah-langkah sebelumnya telah selesai\.",
        r"\s*Setelah bentuk selisih akar sudah diubah dengan sekawan, bentuk limit sudah berupa satu pecahan yang lebih sederhana\.\s*",
        r"\s*Sesuai aturan dasar limit(?: untuk [^,]+)?,\s*",
        r"\s*Karena suatu bilangan dibagi oleh dirinya sendiri bernilai 1,\s*",
    )
    for p in pola:
        hasil = re.sub(p, " ", hasil, flags=re.IGNORECASE)
    hasil = re.sub(r"\s{2,}", " ", hasil).strip()
    if hasil:
        hasil = hasil[0].upper() + hasil[1:]
    hasil = re.sub(
        r"([.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        hasil,
    )
    return hasil


def _buat_langkah(judul: str, penjelasan: str, rumus_latex: str) -> Dict[str, str]:
    return {
        "judul": judul,
        "penjelasan": _ringkas_penjelasan(penjelasan),
        "rumus_latex": rumus_latex,
    }


def _mengandung_accum_bounds(nilai: sp.Expr) -> bool:
    try:
        return any(
            isinstance(sub, AccumBounds) for sub in sp.preorder_traversal(nilai)
        )
    except Exception:
        return False


def _format_hasil(nilai: sp.Expr) -> Tuple[str, str]:
    if isinstance(nilai, AccumBounds):
        lo, hi = sp.latex(nilai.min), sp.latex(nilai.max)
        return (
            r"\text{Tidak ada (berosilasi di antara } " + lo + r" \text{ dan } " + hi + r")",
            f"Tidak ada (berosilasi di antara {nilai.min} dan {nilai.max})",
        )
    if nilai is sp.nan or nilai is sp.zoo:
        return r"\text{Tidak terdefinisi / Tidak ada}", "Tidak terdefinisi / Tidak ada"
    if nilai is sp.oo:
        return r"\infty", "∞"
    if nilai is -sp.oo:
        return r"-\infty", "-∞"

    sederhana = sp.simplify(nilai)
    return sp.latex(sederhana), str(sederhana)


def _titik_teks(titik: sp.Expr) -> str:
    """Representasi teks nilai pendekatan untuk penjelasan langkah."""
    if titik is sp.oo:
        return "∞"
    if titik is -sp.oo:
        return "−∞"
    return str(titik)


def _langkah_hasil_akhir(
    soal_latex: str,
    hasil_latex: str,
    hasil_teks: str,
) -> Dict[str, str]:
    return _buat_langkah(
        "Hasil akhir",
        f"Semua langkah selesai. Jadi, nilai limitnya adalah {hasil_teks}.",
        rf"\boxed{{{soal_latex} = {hasil_latex}}}",
    )


def _normalisasi_tak_hingga(
    expr: sp.Expr,
    var: sp.Symbol,
    p: int,
    titik: sp.Expr,
) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    """Membagi expr dengan var^p dan menyiapkannya untuk substitusi x → ±∞.

    Mengembalikan (bentuk_ternormalisasi, nilai_limit) atau None jika gagal.
    Tanda akar untuk x → -∞ ditangani dengan memakai variabel bantu positif.
    """
    arah = -1 if titik is -sp.oo else 1
    bantu = sp.Symbol("_u", positive=True)
    try:
        expr_bantu = expr.subs(var, arah / bantu)
        ternormal_bantu = sp.simplify(sp.expand(expr_bantu) * bantu**p / arah**p)
        ternormal = ternormal_bantu.subs(bantu, arah / var)
        batas = sp.simplify(ternormal_bantu.subs(bantu, 0))
    except Exception:
        return None
    if ternormal.has(bantu) or not getattr(batas, "is_finite", False):
        return None
    if batas in (sp.nan, sp.zoo):
        return None
    return ternormal, batas


def _normalisasi_tak_hingga_rapi(
    expr: sp.Expr,
    var: sp.Symbol,
    p: int,
    titik: sp.Expr,
) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    """Versi _normalisasi_tak_hingga yang mempertahankan bentuk faktor agar lebih mudah dibaca."""
    arah = -1 if titik is -sp.oo else 1
    bantu = sp.Symbol("_u", positive=True)
    try:
        expr_bantu = expr.subs(var, arah / bantu)
        ternormal_bantu = sp.factor(sp.simplify(expr_bantu * bantu**p / arah**p))
        ternormal = ternormal_bantu.subs(bantu, arah / var)
        batas = sp.simplify(ternormal_bantu.subs(bantu, 0))
    except Exception:
        return None
    if ternormal.has(bantu) or not getattr(batas, "is_finite", False):
        return None
    if batas in (sp.nan, sp.zoo):
        return None
    return ternormal, batas


def _derajat_pertumbuhan(expr: sp.Expr, var: sp.Symbol, maks: int = 8) -> Optional[int]:
    """Menaksir pangkat pertumbuhan expr saat var → +∞."""
    for p in range(maks + 1):
        try:
            calon = expr if p == 0 else expr / var**p
            batas = sp.limit(calon, var, sp.oo)
        except Exception:
            return None
        if getattr(batas, "is_finite", False) and batas != 0:
            return p
    return None


def _mengandung_akar(expr: sp.Expr) -> bool:
    """Memeriksa apakah ekspresi memuat akar kuadrat (pangkat 1/2 atau -1/2)."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and node.exp in (sp.Rational(1, 2), sp.Rational(-1, 2)):
            return True
    return False


def _mengandung_trig(expr: sp.Expr) -> bool:
    """Memeriksa apakah ekspresi memuat fungsi trigonometri."""
    return expr.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)


def _derajat_dominan_polinomial(expr: sp.Expr, var: sp.Symbol) -> Optional[Tuple[int, sp.Expr]]:
    """Mengembalikan (derajat, koefisien_tertinggi) jika expr adalah polinomial dalam var."""
    try:
        if not expr.is_polynomial(var):
            return None
        poli = sp.Poly(expr, var)
        return int(poli.degree()), poli.LC()
    except Exception:
        return None


def _ekstrak_dua_suku_akar(expr: sp.Expr, var: sp.Symbol) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    """Mencari bentuk A - B dengan minimal satu suku berupa akar kuadrat."""
    if not isinstance(expr, sp.Add):
        return None

    suku_pos: List[sp.Expr] = []
    suku_neg: List[sp.Expr] = []

    for suku in expr.args:
        if not suku.has(var):
            suku_pos.append(suku)
            continue
        koef, _ = suku.as_coeff_Mul()
        if koef.is_negative:
            suku_neg.append(-suku)
        else:
            suku_pos.append(suku)

    if suku_pos and suku_neg:
        a = sp.Add(*suku_pos)
        b = sp.Add(*suku_neg)
        if _mengandung_akar(a) or _mengandung_akar(b):
            return a, b
    return None


def _pasangan_selisih_akar_tak_hingga(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    """Mengembalikan (A, B) pada bentuk A - B yang keduanya menuju +∞."""
    pasangan = _ekstrak_dua_suku_akar(expr, var)
    if pasangan is None:
        return None
    a, b = pasangan
    try:
        lim_a = sp.limit(a, var, titik)
        lim_b = sp.limit(b, var, titik)
    except Exception:
        return None
    if lim_a is sp.oo and lim_b is sp.oo:
        return a, b
    return None


def _adalah_bentuk_pecahan_bertingkat(expr: sp.Expr, var: sp.Symbol) -> bool:
    """True jika expr adalah penjumlahan/pengurangan dari sedikitnya dua pecahan."""
    if not isinstance(expr, sp.Add):
        return False
    jumlah_pecahan = 0
    for suku in expr.args:
        if suku.has(var) and sp.fraction(suku)[1] != 1:
            jumlah_pecahan += 1
    return jumlah_pecahan >= 2


def _langkah_pecahan_kompleks(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_latex: str,
    soal_latex: str,
    hasil_teks: str,
) -> Optional[List[Dict[str, str]]]:
    """Langkah untuk pecahan bertingkat dan/atau pecahan yang memuat selisih akar.

    Aturan yang diterapkan: pecahan disamakan penyebutnya terlebih dahulu, sedangkan
    selisih akar diselesaikan dengan mengalikan bentuk sekawan.
    """
    num0, den0 = sp.fraction(expr)
    if den0 == 1:
        return None

    pecahan_penyebut = _adalah_bentuk_pecahan_bertingkat(den0, var)
    pecahan_pembilang = _adalah_bentuk_pecahan_bertingkat(num0, var)
    pasangan_num = (
        None if pecahan_pembilang else _pasangan_selisih_akar_tak_hingga(num0, var, titik)
    )
    pasangan_den = (
        None if pecahan_penyebut else _pasangan_selisih_akar_tak_hingga(den0, var, titik)
    )

    if not (pecahan_penyebut or pecahan_pembilang or pasangan_num or pasangan_den):
        return None

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)
    letak_akar = (
        "pembilang dan penyebut"
        if pasangan_num and pasangan_den
        else ("pembilang" if pasangan_num else "penyebut")
    )
    frasa_bagian_akar = (
        "Pembilang dan penyebut sama-sama memuat selisih akar."
        if pasangan_num and pasangan_den
        else f"Bagian {letak_akar} memuat selisih akar."
    )

    if (pecahan_penyebut or pecahan_pembilang) and (pasangan_num or pasangan_den):
        pembuka = (
            "Bentuk soal memuat penjumlahan/pengurangan pecahan dan selisih akar. Sesuai aturan "
            "dasar limit, pecahan diselesaikan dengan menyamakan penyebutnya terlebih dahulu, "
            "sedangkan selisih akar diselesaikan dengan mengalikan bentuk sekawan."
        )
    elif pecahan_penyebut or pecahan_pembilang:
        pembuka = (
            "Bentuk soal memuat penjumlahan/pengurangan pecahan. Sesuai aturan dasar limit, "
            "pecahan-pecahan tersebut diselesaikan dengan menyamakan penyebutnya terlebih dahulu "
            "agar menjadi satu pecahan."
        )
    else:
        pembuka = (
            f"{frasa_bagian_akar} Sesuai aturan dasar limit, bentuk akar diselesaikan dengan "
            "mengalikan pembilang dan penyebut dengan bentuk sekawannya."
        )

    if pecahan_penyebut and pecahan_pembilang:
        rencana_awal = (
            "Langkah berikutnya adalah menyamakan penyebut pecahan pada penyebut, lalu pada pembilang."
        )
    elif pecahan_penyebut:
        rencana_awal = "Langkah berikutnya adalah menyamakan penyebut pecahan pada penyebut."
    elif pecahan_pembilang:
        rencana_awal = "Langkah berikutnya adalah menyamakan penyebut pecahan pada pembilang."
    else:
        rencana_awal = (
            f"Langkah berikutnya adalah mengalikan dengan sekawan untuk menangani selisih akar pada {letak_akar}."
        )

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Kenali bentuk soal dan aturan dasar limit",
            f"{pembuka} {rencana_awal}",
            soal_latex,
        )
    ]

    num_cur, den_cur = num0, den0
    dn = dd = None
    nn = nd = None

    if pecahan_penyebut:
        den_tog = sp.together(den0)
        dn_raw, dd = sp.fraction(den_tog)
        dn = sp.expand(dn_raw)
        num_cur = sp.Mul(num0, dd)
        den_cur = dn
        if pecahan_pembilang:
            rencana_setelah = "Langkah berikutnya adalah menyamakan penyebut pecahan pada pembilang."
        elif pasangan_num or pasangan_den:
            rencana_setelah = (
                f"Langkah berikutnya adalah mengalikan dengan sekawan untuk menangani selisih akar pada {letak_akar}."
            )
        else:
            rencana_setelah = (
                f"Langkah berikutnya adalah membagi pembilang dan penyebut dengan pangkat pertumbuhan "
                f"tertinggi lalu mensubstitusikan {var} → {titik_teks}."
            )
        langkah.append(
            _buat_langkah(
                "Samakan penyebut pada bagian penyebut",
                "Penyebut soal berupa penjumlahan/pengurangan pecahan. Samakan penyebut "
                f"pecahan-pecahan tersebut sehingga penyebut gabungannya menjadi {_teks_expr(dd)}. "
                f"Dengan demikian, bentuk limit berubah menjadi satu pecahan seperti pada rumus. "
                f"{rencana_setelah}",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_cur)}}}{{{sp.latex(den_cur)}}}",
            )
        )

    if pecahan_pembilang:
        num_tog = sp.together(num0)
        nn_raw, nd = sp.fraction(num_tog)
        nn = sp.expand(nn_raw)
        if pecahan_penyebut:
            num_cur = sp.Mul(nn, dd)
            den_cur = sp.Mul(nd, dn)
        else:
            num_cur = nn
            den_cur = sp.Mul(nd, den0)
        if pasangan_num or pasangan_den:
            rencana_setelah = (
                f"Langkah berikutnya adalah mengalikan dengan sekawan untuk menangani selisih akar pada {letak_akar}."
            )
        else:
            rencana_setelah = (
                f"Langkah berikutnya adalah membagi pembilang dan penyebut dengan pangkat pertumbuhan "
                f"tertinggi lalu mensubstitusikan {var} → {titik_teks}."
            )
        langkah.append(
            _buat_langkah(
                "Samakan penyebut pada bagian pembilang",
                "Pembilang soal berupa penjumlahan/pengurangan pecahan. Samakan penyebut "
                f"pecahan-pecahan tersebut sehingga pembilang gabungannya menjadi {_teks_expr(nd)}. "
                f"Dengan demikian, bentuk limit berubah menjadi satu pecahan seperti pada rumus. "
                f"{rencana_setelah}",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_cur)}}}{{{sp.latex(den_cur)}}}",
            )
        )

    kedua_pasangan = bool(pasangan_num and pasangan_den)

    def _judul_kali(letak: str) -> str:
        return (
            "Kalikan dengan bentuk sekawan"
            if not kedua_pasangan
            else f"Kalikan {letak} dengan bentuk sekawan"
        )

    def _judul_sederhana(letak: str) -> str:
        return (
            "Sederhanakan hasil perkalian sekawan"
            if not kedua_pasangan
            else f"Sederhanakan hasil sekawan {letak}"
        )

    if pasangan_num:
        a, b = pasangan_num
        sek_num = a + b
        faktor_num = dd if pecahan_penyebut else sp.Integer(1)
        den_dasar = dn if pecahan_penyebut else den0
        a2b2 = sp.expand(a**2 - b**2)
        num_setelah = sp.Mul(a2b2, faktor_num)
        den_setelah = sp.Mul(den_dasar, sek_num)
        if pasangan_den:
            rencana_setelah_num = (
                "Penyebut masih memuat selisih akar, sehingga langkah berikutnya adalah "
                "mengalikan penyebut dengan sekawannya lalu menyederhanakannya."
            )
        else:
            rencana_setelah_num = (
                "Langkah berikutnya adalah membagi pembilang dan penyebut dengan pangkat "
                "pertumbuhan tertinggi, lalu mensubstitusikan nilai tak hingga."
            )

        langkah.append(
            _buat_langkah(
                _judul_kali("pembilang"),
                f"Pembilang memuat selisih akar {_teks_expr(a - b)}. Sesuai aturan dasar limit untuk "
                f"bentuk akar, kalikan pembilang dan penyebut dengan sekawan A + B, yaitu "
                f"{_teks_expr(sek_num)}. Karena suatu bilangan dibagi oleh dirinya sendiri bernilai 1, "
                "perkalian ini tidak mengubah nilai limit. Langkah berikutnya adalah menggunakan "
                "identitas (A − B)(A + B) = A² − B² untuk menyederhanakan bentuk tersebut.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_cur)}}}{{{sp.latex(den_cur)}}} "
                rf"\cdot \frac{{{sp.latex(sek_num)}}}{{{sp.latex(sek_num)}}}",
            )
        )
        langkah.append(
            _buat_langkah(
                _judul_sederhana("pembilang"),
                f"Identitas (A − B)(A + B) = A² − B² mengubah bagian selisih akar menjadi "
                f"A² − B² = {_teks_expr(a2b2)}, sedangkan penyebut memuat sekawan A + B = "
                f"{_teks_expr(sek_num)}. {rencana_setelah_num}",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_setelah)}}}{{{sp.latex(den_setelah)}}}",
            )
        )
        num_cur, den_cur = num_setelah, den_setelah

    if pasangan_den:
        a, b = pasangan_den
        sek_den = a + b
        a2b2 = sp.expand(a**2 - b**2)
        if pasangan_num:
            sek_num = pasangan_num[0] + pasangan_num[1]
            num_setelah = sp.Mul(num_cur, sek_den)
            den_setelah = sp.Mul(a2b2, sek_num)
        else:
            faktor_den = nd if pecahan_pembilang else sp.Integer(1)
            num_setelah = sp.Mul(num_cur, sek_den)
            den_setelah = sp.Mul(faktor_den, a2b2)

        langkah.append(
            _buat_langkah(
                _judul_kali("penyebut"),
                f"Penyebut memuat selisih akar {_teks_expr(a - b)}. Sesuai aturan dasar limit untuk "
                f"bentuk akar, kalikan pembilang dan penyebut dengan sekawan A + B, yaitu "
                f"{_teks_expr(sek_den)}. Karena suatu bilangan dibagi oleh dirinya sendiri bernilai 1, "
                "perkalian ini tidak mengubah nilai limit. Langkah berikutnya adalah menggunakan "
                "identitas (A − B)(A + B) = A² − B² untuk menyederhanakan penyebut.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_cur)}}}{{{sp.latex(den_cur)}}} "
                rf"\cdot \frac{{{sp.latex(sek_den)}}}{{{sp.latex(sek_den)}}}",
            )
        )
        langkah.append(
            _buat_langkah(
                _judul_sederhana("penyebut"),
                f"Identitas (A − B)(A + B) = A² − B² mengubah penyebut menjadi "
                f"A² − B² = {_teks_expr(a2b2)}, sedangkan pembilang memuat sekawan A + B = "
                f"{_teks_expr(sek_den)}. Langkah berikutnya adalah membagi pembilang dan penyebut "
                "dengan pangkat pertumbuhan tertinggi, lalu mensubstitusikan nilai tak hingga.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_setelah)}}}{{{sp.latex(den_setelah)}}}",
            )
        )
        num_cur, den_cur = num_setelah, den_setelah

    deg_num = _derajat_pertumbuhan(num_cur, var)
    deg_den = _derajat_pertumbuhan(den_cur, var)
    p = max(deg_num, deg_den) if deg_num is not None and deg_den is not None else None

    norm_num = norm_den = None
    pembagi_label = ""
    if p is not None and p >= 1:
        pembagi_label = f"{var}^{p}" if p > 1 else f"{var}"
        norm_num = _normalisasi_tak_hingga_rapi(num_cur, var, p, titik)
        if norm_num is None:
            norm_num = _normalisasi_tak_hingga(num_cur, var, p, titik)
        norm_den = _normalisasi_tak_hingga_rapi(den_cur, var, p, titik)
        if norm_den is None:
            norm_den = _normalisasi_tak_hingga(den_cur, var, p, titik)

    if norm_num is not None and norm_den is not None:
        num_bagi, batas_num = norm_num
        den_bagi, batas_den = norm_den

        proses_sebelum: List[str] = []
        if pecahan_penyebut or pecahan_pembilang:
            proses_sebelum.append("penyebut pecahan sudah disamakan")
        if pasangan_num or pasangan_den:
            proses_sebelum.append("bentuk selisih akar sudah diubah dengan sekawan")
        awalan = (
            "Setelah " + " dan ".join(proses_sebelum) + ", " if proses_sebelum else "Setelah "
        )

        if titik is -sp.oo:
            catatan_arah = (
                f"Karena {var} → −∞ (negatif), berlaku √({var}²) = |{var}| = −{var}; tanda negatif "
                "ini tetap diperhitungkan saat menyederhanakan akar. "
            )
        else:
            catatan_arah = (
                f"Karena {var} → +∞ (positif), berlaku √({var}²) = |{var}| = {var}; tanda positif "
                "dipertahankan saat menyederhanakan akar. "
            )
        if not (_mengandung_akar(num_cur) or _mengandung_akar(den_cur)):
            catatan_arah = ""

        langkah.append(
            _buat_langkah(
                f"Bagi pembilang dan penyebut dengan {pembagi_label}",
                f"{awalan}bentuk limit sudah berupa satu pecahan yang lebih sederhana. Bagi pembilang "
                f"dan penyebut dengan {pembagi_label}, yaitu pangkat pertumbuhan tertinggi. "
                f"{catatan_arah}Suku-suku yang masih memuat {var} di penyebut akan menuju 0 saat "
                f"{var} → {titik_teks}. Langkah berikutnya adalah mensubstitusikan nilai tak hingga "
                "ke bentuk yang sudah disederhanakan.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
            )
        )

        if batas_den != 0:
            langkah.append(
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    f"Substitusi {var} → {titik_teks} membuat semua suku yang memuat 1/{var} atau "
                    f"pangkatnya menjadi 0. Pembilang menuju {_teks_expr(batas_num)} dan penyebut "
                    f"menuju {_teks_expr(batas_den)}, sehingga limitnya adalah "
                    f"{_teks_expr(batas_num)}/{_teks_expr(batas_den)} = {hasil_teks}. Langkah "
                    "terakhir adalah menuliskan kesimpulan akhir.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} = "
                    rf"\frac{{{sp.latex(batas_num)}}}{{{sp.latex(batas_den)}}} = {hasil_latex}",
                )
            )
        else:
            langkah.append(
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    f"Substitusi {var} → {titik_teks} membuat pembilang menuju "
                    f"{_teks_expr(batas_num)} sedangkan penyebut menuju 0. Nilai limit ditentukan "
                    f"oleh tanda dan laju perubahan penyebut, dengan hasil {hasil_teks}. Langkah "
                    "terakhir adalah menuliskan kesimpulan akhir.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} = {hasil_latex}",
                )
            )
    else:
        langkah.append(
            _buat_langkah(
                "Substitusi nilai tak hingga",
                f"Setelah bentuk pecahan dan/atau akar disederhanakan, substitusikan {var} → "
                f"{titik_teks}. Suku-suku yang menuju 0 dihilangkan sehingga diperoleh nilai limit "
                f"{hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan akhir.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_cur)}}}{{{sp.latex(den_cur)}}} = {hasil_latex}",
            )
        )

    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


def _langkah_rasionalisasi(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_latex: str,
    soal_latex: str,
    hasil_teks: str,
) -> Optional[List[Dict[str, str]]]:
    """Menyusun langkah perkalian sekawan untuk bentuk tak tentu ∞ - ∞ yang memuat akar."""
    pasangan = _ekstrak_dua_suku_akar(expr, var)
    if pasangan is None:
        return None

    a, b = pasangan
    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)

    try:
        lim_a = sp.limit(a, var, titik)
        lim_b = sp.limit(b, var, titik)
    except Exception:
        return None

    if not (lim_a is sp.oo and lim_b is sp.oo):
        return None

    num_raw = sp.expand(a**2 - b**2)
    den_raw = a + b
    sekawan_expr = a + b
    eksp_awal_latex = rf"{sp.latex(a)} - {sp.latex(b)}"

    info_deg = _derajat_dominan_polinomial(num_raw, var)
    p = info_deg[0] if info_deg is not None and info_deg[0] >= 1 else None

    norm_num = norm_den = None
    pembagi_label = ""
    if p is not None:
        pembagi_label = f"{var}^{p}" if p > 1 else f"{var}"
        norm_num = _normalisasi_tak_hingga(num_raw, var, p, titik)
        norm_den = _normalisasi_tak_hingga(den_raw, var, p, titik)

    bisa_dibagi = norm_num is not None and norm_den is not None

    if titik is -sp.oo:
        catatan_arah = (
            f"Karena {var} → −∞ (negatif), berlaku √({var}²) = |{var}| = −{var}, "
            "sehingga tanda negatif ikut muncul saat mengeluarkan faktor dari dalam akar."
        )
    else:
        catatan_arah = (
            f"Karena {var} → +∞ (positif), berlaku √({var}²) = |{var}| = {var}, "
            "sehingga tanda positif dipertahankan saat mengeluarkan faktor dari dalam akar."
        )

    if bisa_dibagi:
        rencana_setelah_sekawan = (
            f"Langkah berikutnya adalah membagi pembilang dan penyebut dengan {pembagi_label} "
            f"agar suku-suku yang tidak dominan menuju 0 saat {var} → {titik_teks}."
        )
    else:
        rencana_setelah_sekawan = (
            f"Langkah berikutnya adalah mensubstitusikan {var} → {titik_teks} ke bentuk pecahan tersebut."
        )

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Identifikasi bentuk tak tentu ∞ − ∞",
            f"Saat {var} → {titik_teks}, suku pertama dan suku kedua sama-sama menuju ∞, sehingga bentuk "
            f"limitnya adalah ∞ − ∞. Bentuk ini belum dapat dievaluasi langsung karena termasuk bentuk "
            "tak tentu. Langkah berikutnya adalah merasionalisasi bentuk tersebut dengan mengalikan "
            "sekawan dari selisih akar.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \left({eksp_awal_latex}\right) \longrightarrow \infty - \infty",
        ),
        _buat_langkah(
            "Kalikan dengan bentuk sekawan",
            f"Kalikan pembilang dan penyebut dengan sekawan A + B, yaitu {_teks_expr(sekawan_expr)}. "
            "Karena suatu bilangan dibagi oleh dirinya sendiri bernilai 1, perkalian ini tidak mengubah "
            "nilai limit. Langkah berikutnya adalah menggunakan identitas (A − B)(A + B) = A² − B² "
            "untuk menyederhanakan pembilang.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} "
            rf"\left({eksp_awal_latex}\right) \cdot \frac{{{sp.latex(sekawan_expr)}}}{{{sp.latex(sekawan_expr)}}}",
        ),
        _buat_langkah(
            "Sederhanakan hasil perkalian sekawan",
            f"Identitas (A − B)(A + B) = A² − B² mengubah pembilang menjadi A² − B² = {_teks_expr(num_raw)} "
            f"dan menyisakan penyebut A + B = {_teks_expr(den_raw)}. Bentuk ∞ − ∞ kini berubah menjadi "
            f"bentuk pecahan biasa. {rencana_setelah_sekawan}",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_raw)}}}{{{sp.latex(den_raw)}}}",
        ),
    ]

    if bisa_dibagi:
        num_bagi, batas_num = norm_num
        den_bagi, batas_den = norm_den

        langkah.append(
            _buat_langkah(
                f"Bagi pembilang dan penyebut dengan {pembagi_label}",
                f"Setiap suku pada pembilang dan penyebut dibagi dengan {pembagi_label}, yaitu pangkat "
                f"tertinggi dari suku-suku yang tersisa. {catatan_arah} Setelah pembagian ini, suku-suku "
                f"yang masih memuat {var} di penyebut akan menuju 0 saat {var} → {titik_teks}. "
                "Langkah berikutnya adalah mensubstitusikan nilai tak hingga ke bentuk yang sudah "
                "disederhanakan.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
            )
        )

        if batas_den != 0:
            langkah.append(
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    f"Substitusi {var} → {titik_teks} ke bentuk hasil pembagian membuat semua suku yang "
                    f"memuat 1/{var} atau pangkatnya menjadi 0. Pembilang menuju {_teks_expr(batas_num)} dan "
                    f"penyebut menuju {_teks_expr(batas_den)}, sehingga limitnya adalah "
                    f"{_teks_expr(batas_num)}/{_teks_expr(batas_den)} = {hasil_teks}. Langkah terakhir adalah "
                    "menuliskan kesimpulan akhir.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
                    rf"= \frac{{{sp.latex(batas_num)}}}{{{sp.latex(batas_den)}}} = {hasil_latex}",
                )
            )
        else:
            langkah.append(
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    f"Substitusi {var} → {titik_teks} ke bentuk hasil pembagian membuat pembilang menuju "
                    f"{batas_num} sedangkan penyebut menuju 0. Nilai limit karena itu ditentukan oleh tanda "
                    f"dan laju perubahan penyebut, dan diperoleh hasil {hasil_teks}. Langkah terakhir adalah "
                    "menuliskan kesimpulan akhir.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} = {hasil_latex}",
                )
            )

        langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
        return langkah

    langkah.append(
        _buat_langkah(
            "Substitusi nilai tak hingga",
            f"Setelah bentuk sekawan disederhanakan, substitusikan {var} → {titik_teks} ke pecahan tersebut. "
            f"{catatan_arah} Suku-suku yang menuju 0 dihilangkan sehingga tersisa nilai limit {hasil_teks}. "
            "Langkah terakhir adalah menuliskan kesimpulan akhir.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} "
            rf"\frac{{{sp.latex(num_raw)}}}{{{sp.latex(den_raw)}}} = {hasil_latex}",
        )
    )
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


def _langkah_pecahan_polinomial(
    num: sp.Expr,
    den: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_akhir: sp.Expr,
    hasil_latex: str,
    soal_latex: str,
    hasil_teks: str,
) -> Optional[List[Dict[str, str]]]:
    """Menyusun langkah pembagian dengan pangkat tertinggi untuk pecahan polinomial."""
    info_num = _derajat_dominan_polinomial(num, var)
    info_den = _derajat_dominan_polinomial(den, var)
    if info_num is None or info_den is None:
        return None

    deg_num, lc_num = info_num
    deg_den, lc_den = info_den
    if deg_den == 0 and deg_num == 0:
        return None

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)
    p = max(deg_num, deg_den)
    pembagi = var**p
    pembagi_label = f"{var}^{p}" if p > 1 else f"{var}"
    num_bagi = sp.expand(num / pembagi)
    den_bagi = sp.expand(den / pembagi)

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Identifikasi derajat tertinggi pembilang dan penyebut",
            f"Perhatikan pangkat tertinggi yang muncul pada pembilang dan penyebut. Pembilang berderajat "
            f"{deg_num} dengan koefisien utama {lc_num}, sedangkan penyebut berderajat {deg_den} dengan "
            f"koefisien utama {lc_den}. Saat {var} → {titik_teks}, suku berpangkat tertinggi mendominasi "
            "sehingga bentuk pecahan ini menuju bentuk tak tentu ∞/∞. Strategi baku untuk limit pecahan "
            f"polinomial di tak hingga adalah membagi pembilang dan penyebut dengan pangkat tertinggi, "
            f"yaitu {pembagi_label}. Langkah berikutnya adalah melakukan pembagian tersebut.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}}",
        ),
        _buat_langkah(
            f"Bagi pembilang dan penyebut dengan {pembagi_label}",
            f"Bagikan {pembagi_label} ke setiap suku pada pembilang dan penyebut. Setelah pembagian ini, "
            f"setiap suku menjadi konstanta atau konstanta yang dibagi pangkat {var}. Saat {var} → "
            f"{titik_teks}, suku yang masih memuat {var} di penyebut menuju 0 sehingga hanya suku konstan "
            "yang tersisa. Langkah berikutnya adalah menghitung batas dari suku-suku konstan tersebut.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
        ),
    ]

    if deg_num < deg_den:
        penjelasan_substitusi = (
            f"Setelah pembagian, pembilang hanya menyisakan suku-suku berpangkat negatif sehingga menuju 0, "
            f"sedangkan penyebut menuju koefisien utamanya, yaitu {lc_den}. Jadi limitnya adalah "
            f"0/{lc_den} = {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan."
        )
        rumus_substitusi = (
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
            rf"= \frac{{0}}{{{sp.latex(lc_den)}}} = {hasil_latex}"
        )
    elif deg_num == deg_den:
        penjelasan_substitusi = (
            f"Semua suku yang memuat 1/{var} atau pangkatnya bernilai 0 saat {var} → {titik_teks}. "
            f"Pembilang menyisakan koefisien utama {lc_num} dan penyebut menyisakan {lc_den}, sehingga "
            f"limitnya adalah perbandingan kedua koefisien utama, yaitu {hasil_teks}. Langkah terakhir "
            "adalah menuliskan kesimpulan."
        )
        rasio_latex = rf"\frac{{{sp.latex(lc_num)}}}{{{sp.latex(lc_den)}}}"
        rasio_sederhana = sp.simplify(lc_num / lc_den)
        if sp.latex(rasio_sederhana) == hasil_latex:
            bagian_akhir = rasio_latex
        else:
            bagian_akhir = rf"{rasio_latex} = {hasil_latex}"
        rumus_substitusi = (
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
            rf"= {bagian_akhir}"
        )
    else:
        penjelasan_substitusi = (
            f"Setelah pembagian, pembilang menuju koefisien utamanya {lc_num}, sedangkan penyebut menuju 0 "
            f"karena semua suku penyebut masih memuat 1/{var} berpangkat positif. Pembilang tetap tak nol "
            "sementara penyebut mengecil menuju 0, sehingga nilai limit tumbuh tanpa batas sesuai arah "
            f"{var} → {titik_teks} dan selisih derajat {deg_num - deg_den}; hasilnya adalah {hasil_teks}. "
            "Langkah terakhir adalah menuliskan kesimpulan."
        )
        rumus_substitusi = (
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
            rf"= {hasil_latex}"
        )

    langkah.append(
        _buat_langkah("Substitusi nilai tak hingga", penjelasan_substitusi, rumus_substitusi)
    )
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


def _langkah_pecahan_akar(
    num: sp.Expr,
    den: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_latex: str,
    soal_latex: str,
    hasil_teks: str,
) -> Optional[List[Dict[str, str]]]:
    """Menyusun langkah untuk pecahan yang memuat akar kuadrat (memperhatikan |x| saat x -> -∞)."""
    if not (_mengandung_akar(num) or _mengandung_akar(den)):
        return None

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)

    deg_num = _derajat_pertumbuhan(num, var)
    deg_den = _derajat_pertumbuhan(den, var)
    p = max(deg_num, deg_den) if deg_num is not None and deg_den is not None else None

    bisa_dibagi = False
    norm_num = norm_den = None
    pembagi_label = ""
    if p is not None and p >= 1:
        pembagi_label = f"{var}^{p}" if p > 1 else f"{var}"
        norm_num = _normalisasi_tak_hingga(num, var, p, titik)
        norm_den = _normalisasi_tak_hingga(den, var, p, titik)
        bisa_dibagi = norm_num is not None and norm_den is not None

    if titik is -sp.oo:
        catatan_tanda = (
            f"Karena {var} → −∞ (negatif), berlaku √({var}²) = |{var}| = −{var}. "
            "Tanda negatif ini harus diperhitungkan saat mengeluarkan faktor dari dalam akar."
        )
    else:
        catatan_tanda = (
            f"Karena {var} → +∞ (positif), berlaku √({var}²) = |{var}| = {var}. "
            "Faktor pangkat tertinggi dapat dikeluarkan dari dalam akar tanpa tanda negatif."
        )

    if bisa_dibagi:
        rencana_setelah_identifikasi = (
            f"Langkah berikutnya adalah membagi pembilang dan penyebut dengan {pembagi_label}, yaitu "
            "pangkat pertumbuhan tertinggi yang muncul pada fungsi."
        )
    else:
        rencana_setelah_identifikasi = (
            f"Langkah berikutnya adalah mensubstitusikan {var} → {titik_teks} setelah faktor dominan diolah."
        )

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Identifikasi bentuk pecahan dengan akar",
            f"Bentuk ini berupa pecahan yang memuat akar. Saat {var} → {titik_teks}, pembilang dan penyebut "
            f"sama-sama membesar menuju ∞ sehingga muncul bentuk tak tentu ∞/∞. {catatan_tanda} "
            f"{rencana_setelah_identifikasi}",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}}",
        )
    ]

    if bisa_dibagi:
        num_bagi, batas_num = norm_num
        den_bagi, batas_den = norm_den
        langkah.append(
            _buat_langkah(
                f"Bagi pembilang dan penyebut dengan {pembagi_label}",
                f"Setiap suku pada pembilang dan penyebut dibagi dengan {pembagi_label}. Aturan tanda akar "
                f"pada langkah sebelumnya tetap digunakan saat menyederhanakan akar. Setelah pembagian ini, "
                f"suku-suku yang memuat 1/{var} atau pangkatnya akan menuju 0 saat {var} → {titik_teks}. "
                "Langkah berikutnya adalah mensubstitusikan nilai tak hingga ke bentuk yang sudah "
                "disederhanakan.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
            )
        )
        if batas_den != 0:
            langkah.append(
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    f"Substitusi {var} → {titik_teks} ke bentuk hasil pembagian membuat semua suku berpangkat "
                    f"negatif menuju 0. Pembilang menuju {_teks_expr(batas_num)} dan penyebut menuju "
                    f"{_teks_expr(batas_den)}, sehingga limitnya adalah {_teks_expr(batas_num)}/"
                    f"{_teks_expr(batas_den)} = {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
                    rf"= \frac{{{sp.latex(batas_num)}}}{{{sp.latex(batas_den)}}} = {hasil_latex}",
                )
            )
        else:
            langkah.append(
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    f"Substitusi {var} → {titik_teks} membuat pembilang menuju {batas_num} sedangkan "
                    f"penyebut menuju 0. Nilai limit karena itu ditentukan oleh tanda dan laju perubahan "
                    f"penyebut, dengan hasil {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} = {hasil_latex}",
                )
            )
        langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
        return langkah

    langkah.append(
        _buat_langkah(
            "Substitusi nilai tak hingga",
            f"Setelah faktor dominan diolah, substitusikan {var} → {titik_teks} ke bentuk tersebut. "
            f"Suku-suku yang menuju 0 dihilangkan sehingga diperoleh nilai limit {hasil_teks}. "
            "Langkah terakhir adalah menuliskan kesimpulan.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} "
            rf"\frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} = {hasil_latex}",
        )
    )
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


_FUNGSI_TRIG_TERBATAS = (sp.sin, sp.cos)
_FUNGSI_TRIG_SEMUA = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)


def _kumpulkan_argumen_trig(expr: sp.Expr) -> List[sp.Expr]:
    argumen: List[sp.Expr] = []
    for node in sp.preorder_traversal(expr):
        if getattr(node, "func", None) in _FUNGSI_TRIG_SEMUA:
            argumen.extend(node.args)
    return argumen


def _hanya_trig_terbatas(expr: sp.Expr) -> bool:
    for node in sp.preorder_traversal(expr):
        fungsi = getattr(node, "func", None)
        if fungsi in _FUNGSI_TRIG_SEMUA and fungsi not in _FUNGSI_TRIG_TERBATAS:
            return False
    return True


def _derajat_bagian_trig(part: sp.Expr, var: sp.Symbol) -> Optional[int]:
    """Menaksir derajat bagian aljabar dengan menganggap sin/cos sebagai konstanta terbatas."""
    dummy = sp.Symbol("_B")
    try:
        ganti = part.replace(
            lambda node: isinstance(node, sp.Function)
            and node.func in _FUNGSI_TRIG_TERBATAS,
            lambda _node: dummy,
        )
        if not ganti.is_polynomial(var):
            return None
        return int(sp.Poly(ganti, var).degree())
    except Exception:
        return None


def _bersihkan_suku_trig(
    part: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
) -> Optional[Tuple[sp.Expr, List[sp.Expr]]]:
    """Memisahkan suku trigonometri yang menuju 0 dari bagian aljabar."""
    if isinstance(part, sp.Add):
        terms = list(part.args)
    else:
        terms = [part]

    bersih: List[sp.Expr] = []
    suku_trig: List[sp.Expr] = []
    for term in terms:
        if not _mengandung_trig(term):
            bersih.append(term)
            continue
        if not _hanya_trig_terbatas(term):
            return None
        try:
            batas_term = sp.limit(term, var, titik)
        except Exception:
            return None
        if batas_term != 0:
            return None
        suku_trig.append(term)

    if not suku_trig:
        return None
    bagian_bersih = sp.Add(*bersih) if bersih else sp.S.Zero
    return bagian_bersih, suku_trig


def _batas_trig_terbatas(term: sp.Expr) -> Optional[sp.Expr]:
    try:
        tanpa_trig = term.replace(
            lambda node: isinstance(node, sp.Function)
            and node.func in _FUNGSI_TRIG_TERBATAS,
            lambda _node: sp.S.One,
        )
        return sp.simplify(sp.Abs(tanpa_trig))
    except Exception:
        return None


def _langkah_trig_resiprokal(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_akhir: sp.Expr,
    hasil_latex: str,
    hasil_teks: str,
    soal_latex: str,
) -> Optional[List[Dict[str, str]]]:
    """Menangani trigonometri dengan argumen 1/x melalui substitusi u = 1/x."""
    if not _mengandung_trig(expr):
        return None

    u = sp.Symbol("u")
    try:
        transformed = sp.simplify(sp.together(expr.subs(var, 1 / u)))
    except Exception:
        return None
    if transformed.has(var) or not transformed.has(u):
        return None

    argumen_trig = _kumpulkan_argumen_trig(transformed)
    if not argumen_trig:
        return None
    for argumen in argumen_trig:
        try:
            if sp.limit(argumen, u, 0) != 0:
                return None
        except Exception:
            return None

    arah = "+" if titik is sp.oo else "-"
    try:
        hasil_dua_arah = sp.limit(transformed, u, 0)
        hasil_searah = sp.limit(transformed, u, 0, dir=arah)
    except Exception:
        return None
    if not getattr(hasil_dua_arah, "is_finite", False):
        return None
    if getattr(hasil_searah, "is_finite", None) is not True:
        return None
    try:
        if sp.simplify(hasil_dua_arah - hasil_akhir) != 0:
            return None
        if sp.simplify(hasil_searah - hasil_akhir) != 0:
            return None
    except Exception:
        return None

    try:
        from .limit_trigonometri import selesaikan_limit_trigonometri

        hasil_substitusi = selesaikan_limit_trigonometri(
            sp.sstr(transformed), titik_str="0", variabel_str="u"
        )
    except Exception:
        return None
    if not hasil_substitusi.get("berhasil"):
        return None

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)
    sisi_teks = "positif" if arah == "+" else "negatif"
    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            f"Substitusi balik u = 1/{var}",
            f"Karena {var} menuju {titik_teks}, ambil u = 1/{var}. Saat {var} menuju "
            f"{titik_teks}, u menuju 0 dari sisi {sisi_teks}. Substitusi ini mengubah "
            "limit trigonometri di tak hingga menjadi limit trigonometri di sekitar 0 "
            "sehingga rumus dasar limit trigonometri dapat digunakan.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} {sp.latex(expr)} = "
            rf"\lim_{{u \to 0^{{{arah}}}}} {sp.latex(transformed)}",
        )
    ]
    for step in hasil_substitusi.get("langkah", []):
        if step.get("judul") == "Hasil akhir":
            continue
        langkah.append(step)
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


def _langkah_trig_terbatas(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_akhir: sp.Expr,
    hasil_latex: str,
    hasil_teks: str,
    soal_latex: str,
) -> Optional[List[Dict[str, str]]]:
    """Menangani limit hingga di tak hingga dengan suku sin/cos terbatas dan suku dominan."""
    if not _hanya_trig_terbatas(expr):
        return None
    if not getattr(hasil_akhir, "is_finite", False):
        return None

    try:
        num, den = sp.fraction(sp.together(expr))
    except Exception:
        return None
    if den == 1:
        return None

    deg_num = _derajat_bagian_trig(num, var)
    deg_den = _derajat_bagian_trig(den, var)
    if deg_num is None or deg_den is None:
        return None
    p = max(deg_num, deg_den)
    if p < 1:
        return None

    try:
        pembagi = var**p
        num_bagi = sp.expand(sp.together(num / pembagi))
        den_bagi = sp.expand(sp.together(den / pembagi))
    except Exception:
        return None

    hasil_num = _bersihkan_suku_trig(num_bagi, var, titik)
    if hasil_num is None:
        if _mengandung_trig(num_bagi):
            return None
        num_bersih, suku_trig_num = num_bagi, []
    else:
        num_bersih, suku_trig_num = hasil_num

    hasil_den = _bersihkan_suku_trig(den_bagi, var, titik)
    if hasil_den is None:
        if _mengandung_trig(den_bagi):
            return None
        den_bersih, suku_trig_den = den_bagi, []
    else:
        den_bersih, suku_trig_den = hasil_den

    if not suku_trig_num and not suku_trig_den:
        return None

    try:
        batas_num = sp.limit(num_bersih, var, titik)
        batas_den = sp.limit(den_bersih, var, titik)
    except Exception:
        return None
    if not getattr(batas_num, "is_finite", False) or not getattr(
        batas_den, "is_finite", False
    ):
        return None
    if batas_den == 0:
        return None
    rasio = sp.simplify(batas_num / batas_den)
    try:
        if sp.simplify(rasio - hasil_akhir) != 0:
            return None
    except Exception:
        return None

    batas_rumus: List[str] = []
    for suku_trig in (suku_trig_num, suku_trig_den):
        if not suku_trig:
            continue
        total = sp.Add(*suku_trig)
        daftar_batas = [_batas_trig_terbatas(term) for term in suku_trig]
        if any(item is None for item in daftar_batas):
            return None
        batas_total = sp.simplify(sp.Add(*daftar_batas))
        try:
            batas_batas = sp.limit(batas_total, var, titik)
        except Exception:
            return None
        if batas_batas != 0:
            return None
        batas_rumus.append(
            rf"\left|{sp.latex(total)}\right| \le {sp.latex(batas_total)} "
            r"\longrightarrow 0"
        )
    if not batas_rumus:
        return None

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)
    pembagi_label = f"{var}^{p}" if p > 1 else str(var)
    bagian_pecahan = rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}"
    bagian_squeeze = r" \qquad ".join(batas_rumus)
    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Identifikasi suku dominan dan suku trigonometri terbatas",
            f"Ekspresi memuat fungsi trigonometri yang nilainya terbatas di antara -1 dan 1, "
            f"sedangkan bagian aljabar di sekitarnya menentukan pertumbuhan saat {var} menuju "
            f"{titik_teks}. Untuk melihat perilaku limitnya, bagi pembilang dan penyebut dengan "
            f"{pembagi_label}, yaitu pangkat pertumbuhan tertinggi. Setelah pembagian ini, suku "
            "trigonometri akan menuju 0 melalui Teorema Apit, sedangkan suku lainnya dapat "
            "dihitung dengan substitusi.",
            rf"{soal_latex}",
        ),
        _buat_langkah(
            f"Bagi pembilang dan penyebut dengan {pembagi_label}",
            f"Bagikan {pembagi_label} ke setiap suku pada pembilang dan penyebut. Suku-suku "
            "trigonometri kini berbentuk fungsi terbatas dibagi pangkat yang membesar, sehingga "
            "dapat diapit oleh fungsi yang menuju 0. Bentuk hasil pembagian ditunjukkan pada "
            "rumus berikut.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} {bagian_pecahan}",
        ),
        _buat_langkah(
            "Terapkan Teorema Apit pada suku trigonometri",
            "Karena nilai sinus dan kosinus selalu berada di antara -1 dan 1, setiap suku "
            "trigonometri setelah dibagi pangkat yang membesar dapat diapit oleh dua fungsi "
            "yang sama-sama menuju 0. Sesuai aturan dasar limit untuk bentuk terbatas, suku "
            "trigonometri tersebut menuju 0. Suku-suku aljabar lainnya dihitung dengan "
            "substitusi nilai tak hingga.",
            bagian_squeeze,
        ),
        _buat_langkah(
            "Substitusi nilai tak hingga",
            f"Suku-suku trigonometri yang telah diapit menuju 0, sehingga bentuk limit "
            f"tersisa sama dengan hasil substitusi bagian aljabar. Diperoleh nilai limit "
            f"{hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} {bagian_pecahan} = "
            rf"\frac{{{sp.latex(batas_num)}}}{{{sp.latex(batas_den)}}} = {hasil_latex}",
        ),
    ]
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


def _langkah_trig_osilasi(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_latex: str,
    hasil_teks: str,
    soal_latex: str,
) -> List[Dict[str, str]]:
    """Menjelaskan limit trigonometri yang tidak ada karena berosilasi."""
    titik_teks = _titik_teks(titik)
    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Analisis osilasi fungsi trigonometri",
            f"Saat {var} menuju {titik_teks}, fungsi trigonometri di dalam ekspresi terus "
            "berosilasi secara periodik sehingga tidak pernah menuju satu nilai tetap. "
            "Limit tidak dapat diperoleh hanya dengan substitusi nilai tak hingga.",
            rf"{soal_latex}",
        )
    ]

    n = sp.Symbol("n", integer=True, positive=True)
    fase_ujian = [
        sp.Integer(0),
        sp.pi / 2,
        sp.pi,
        sp.pi / 4,
        sp.pi / 8,
        sp.pi / 16,
        sp.pi / 32,
        sp.pi / 64,
    ]
    ditemukan: List[Tuple[sp.Expr, sp.Expr]] = []
    for fase in fase_ujian:
        try:
            nilai_n = sp.limit(expr.subs(var, fase + 2 * sp.pi * n), n, sp.oo)
        except Exception:
            continue
        tak_hingga = nilai_n in (sp.oo, -sp.oo)
        if not getattr(nilai_n, "is_finite", False) and not tak_hingga:
            continue
        if not tak_hingga and getattr(nilai_n, "is_real", None) is False:
            continue
        nilai_bersih = nilai_n if tak_hingga else sp.simplify(nilai_n)
        try:
            if any(sp.simplify(nilai_bersih - item[1]) == 0 for item in ditemukan):
                continue
        except Exception:
            continue
        ditemukan.append((fase, nilai_bersih))
        if len(ditemukan) >= 2:
            break

    if len(ditemukan) >= 2:
        fase_a, nilai_a = ditemukan[0]
        fase_b, nilai_b = ditemukan[1]

        def _barisan_latex(fase: sp.Expr) -> str:
            if fase == 0:
                return r"2n\pi"
            return rf"{sp.latex(fase)} + 2n\pi"

        langkah.append(
            _buat_langkah(
                "Bandingkan nilai pada dua barisan menuju tak hingga",
                "Pilih dua barisan nilai variabel yang sama-sama menuju tak hingga. Jika nilai "
                "fungsi pada kedua barisan tersebut berbeda, maka fungsi tidak mungkin menuju "
                "satu nilai limit yang sama.",
                rf"x_n = {_barisan_latex(fase_a)},\quad f(x_n) \to {sp.latex(nilai_a)}"
                rf"\qquad y_n = {_barisan_latex(fase_b)},\quad f(y_n) \to {sp.latex(nilai_b)}",
            )
        )

    langkah.append(
        _buat_langkah(
            "Simpulkan limit tidak ada",
            "Nilai fungsi terus berubah mengikuti pola osilasi dan tidak mengerucut ke satu "
            f"bilangan. Jadi, {hasil_teks}.",
            r"\text{Limit tidak ada karena fungsi berosilasi tanpa menuju satu nilai tetap}",
        )
    )
    return langkah


def _langkah_produk_akar_trig(
    expr: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_akhir: sp.Expr,
    hasil_latex: str,
    soal_latex: str,
    hasil_teks: str,
) -> Optional[List[Dict[str, str]]]:
    """Langkah ringkas untuk hasil kali faktor akar dan faktor trigonometri resiprokal."""
    if titik is not -sp.oo or not _mengandung_akar(expr) or not _mengandung_trig(expr):
        return None
    if not isinstance(expr, sp.Mul):
        return None

    args = list(sp.Mul.make_args(expr))
    calon_akar = [
        f for f in args if isinstance(f, sp.Add) and _mengandung_akar(f)
    ]
    calon_trig = [
        f for f in args if _mengandung_trig(f) and not _mengandung_akar(f)
    ]
    if len(calon_akar) != 1 or len(calon_trig) != 1:
        return None

    rad = calon_akar[0]
    trig = calon_trig[0]
    sisa = [f for f in args if f is not rad and f is not trig]
    try:
        rest = sp.simplify(sp.Mul(*sisa))
        f2 = sp.simplify(trig * rest)
        L1 = sp.limit(rad, var, titik)
        L2 = sp.limit(f2, var, titik)
    except Exception:
        return None

    if any(
        not getattr(nilai, "is_finite", False) or nilai in (sp.nan, sp.zoo)
        for nilai in (L1, L2)
    ):
        return None
    try:
        if sp.simplify(L1 * L2 - hasil_akhir) != 0:
            return None
    except Exception:
        return None

    t = sp.Symbol("t", positive=True)
    try:
        rsub = sp.expand(rad.subs(var, -t))
        suku_rsub = list(sp.Add.make_args(rsub))
        if len(suku_rsub) != 2:
            return None
        A = next((s for s in suku_rsub if _mengandung_akar(s)), None)
        lin = next((s for s in suku_rsub if not _mengandung_akar(s)), None)
        if A is None or lin is None or not isinstance(A, sp.Pow) or A.exp != sp.Rational(1, 2):
            return None
        if sp.simplify(lin + t) != 0:
            return None
        radicand = A.base
        num = sp.simplify(A**2 - lin**2)
        num_t = sp.simplify(num / t)
        den_t = sp.sqrt(sp.expand(radicand / t**2)) + 1
        L1_num = sp.limit(num_t, t, sp.oo)
        L1_den = sp.limit(den_t, t, sp.oo)
    except Exception:
        return None
    if not getattr(L1_num, "is_finite", False) or not getattr(L1_den, "is_finite", False):
        return None
    if L1_den == 0 or sp.simplify(L1_num / L1_den - L1) != 0:
        return None

    u = sp.Symbol("u", real=True)
    try:
        f2u = sp.simplify(f2.subs(var, 1 / u))
        if f2u.has(var) or not f2u.has(u):
            return None
        try:
            L2_baru = sp.limit(f2u, u, 0, dir="-")
        except Exception:
            L2_baru = sp.limit(f2u, u, 0)
    except Exception:
        return None
    if sp.simplify(L2_baru - L2) != 0:
        return None

    try:
        q = sp.simplify(1 / rest)
        f2_pretty = rf"\frac{{{sp.latex(trig)}}}{{{sp.latex(q)}}}"
    except Exception:
        f2_pretty = sp.latex(f2)

    frac_num, frac_den = sp.fraction(sp.together(f2u))
    arg_trig = frac_num.args[0] if getattr(frac_num, "func", None) is sp.sin else None
    faktor = None
    if arg_trig is not None and frac_den.has(u):
        try:
            a = sp.simplify(arg_trig / u)
            b = sp.simplify(frac_den / u)
            if a.is_number and b.is_number and b != 0:
                faktor = sp.simplify(a / b)
        except Exception:
            faktor = None

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Pisahkan menjadi dua bagian",
            "Limit ini merupakan hasil kali dua faktor yang limitnya ada. Tulis sebagai L = L₁ · L₂, lalu hitung masing-masing bagian.",
            r"L = L_1 \cdot L_2",
        ),
        _buat_langkah(
            "Substitusi x = -t",
            "Karena x → −∞, ambil x = -t sehingga t → ∞. Fungsi kosinus genap, jadi cos(1/x) = cos(1/t).",
            rf"L_1 = \lim_{{t \to \infty}} \left( {sp.latex(A)} - t \right)",
        ),
        _buat_langkah(
            "Kalikan dengan bentuk sekawan",
            "Kalikan pembilang dan penyebut dengan akar yang sama ditambah t, lalu gunakan (A − t)(A + t) = A² − t².",
            rf"L_1 = \lim_{{t \to \infty}} \frac{{\left({sp.latex(radicand)}\right) - t^2}}{{{sp.latex(A)} + t}}"
            rf" = \lim_{{t \to \infty}} \frac{{{sp.latex(num)}}}{{{sp.latex(A)} + t}}",
        ),
        _buat_langkah(
            "Bagi pembilang dan penyebut dengan t",
            "Bagi setiap suku dengan t; di dalam akar, t² dikeluarkan sebagai faktor. Suku yang memuat 1/t dan 1/t² akan menuju 0.",
            rf"L_1 = \lim_{{t \to \infty}} \frac{{{sp.latex(num_t)}}}{{{sp.latex(den_t)}}}",
        ),
        _buat_langkah(
            "Substitusi t → ∞",
            "Saat t → ∞, nilai 1/t → 0 dan cos(1/t) → 1, sehingga limit bagian pertama dapat dihitung.",
            rf"L_1 = \lim_{{t \to \infty}} \frac{{{sp.latex(num_t)}}}{{{sp.latex(den_t)}}}"
            rf" = \frac{{{sp.latex(L1_num)}}}{{{sp.latex(L1_den)}}} = {sp.latex(L1)}",
        ),
        _buat_langkah(
            "Substitusi u = 1/x",
            "Ambil u = 1/x. Saat x → −∞, u → 0⁻, sehingga limit bagian kedua menjadi limit trigonometri di sekitar nol.",
            rf"L_2 = \lim_{{x \to -\infty}} {f2_pretty} = \lim_{{u \to 0^-}} {sp.latex(f2u)}",
        ),
    ]

    if faktor is not None:
        langkah.append(
            _buat_langkah(
                "Gunakan limit trigonometri dasar",
                "Gunakan sin(au)/(au) → 1. Bentuk sin(4u)/(2u) diubah menjadi sin(4u)/(4u) dikali faktor konstanta.",
                rf"L_2 = \lim_{{u \to 0^-}} \frac{{{sp.latex(frac_num)}}}{{{sp.latex(arg_trig)}}}"
                rf" \cdot {sp.latex(faktor)} = 1 \cdot {sp.latex(faktor)} = {sp.latex(L2)}",
            )
        )
    else:
        langkah.append(
            _buat_langkah(
                "Substitusi u → 0⁻",
                "Substitusi u = 0⁻ ke bentuk trigonometri yang sudah disederhanakan.",
                rf"L_2 = \lim_{{u \to 0^-}} {sp.latex(f2u)} = {sp.latex(L2)}",
            )
        )

    langkah.append(
        _buat_langkah(
            "Gabungkan hasil",
            "Kalikan kedua nilai limit yang sudah diperoleh.",
            rf"L = L_1 \cdot L_2 = ({sp.latex(L1)}) \cdot ({sp.latex(L2)}) = {sp.latex(sp.simplify(L1 * L2))}",
        )
    )
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return langkah


def selesaikan_limit_tak_hingga(
    ekspresi_str: str,
    titik_str: str = "oo",
    variabel_str: str = "x",
) -> Dict[str, Any]:
    """Menyelesaikan limit fungsi di tak hingga secara langkah demi langkah."""
    try:
        expr, var = parse_ekspresi(ekspresi_str, variabel=variabel_str)
        titik = parse_nilai_pendekatan(titik_str, mode="tak_hingga")
    except ValueError as err:
        return {
            "berhasil": False,
            "jenis": "Limit Tak Hingga",
            "soal_latex": "",
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": str(err),
        }

    if titik not in (sp.oo, -sp.oo):
        return {
            "berhasil": False,
            "jenis": "Limit Tak Hingga",
            "soal_latex": "",
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": "Untuk Limit Tak Hingga, nilai pendekatan harus berupa oo (+∞) atau -oo (-∞).",
        }

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _titik_teks(titik)
    soal_latex = buat_soal_latex_asli(
        ekspresi_str, var_latex, titik_latex
    ) or rf"\lim_{{{var_latex} \to {titik_latex}}} \left({sp.latex(expr)}\right)"

    try:
        hasil_akhir = sp.limit(expr, var, titik)
    except Exception as exc:
        return {
            "berhasil": False,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": f"Gagal menghitung limit secara simbolik: {exc}",
        }

    if isinstance(hasil_akhir, sp.Limit):
        return {
            "berhasil": False,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": "Limit tidak dapat dievaluasi secara simbolik.",
        }
    if _di_luar_bilangan_real(hasil_akhir):
        return {
            "berhasil": False,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": (
                "Limit berada di luar domain bilangan real karena menghasilkan bilangan kompleks. "
                f"Periksa kembali domain fungsi dan nilai pendekatan {var_latex} → {titik_latex}."
            ),
        }

    if _mengandung_trig(expr) and _mengandung_accum_bounds(hasil_akhir):
        if isinstance(hasil_akhir, AccumBounds):
            hasil_latex, hasil_teks = _format_hasil(hasil_akhir)
        else:
            hasil_latex = r"\text{Tidak ada (berosilasi tanpa batas)}"
            hasil_teks = "Tidak ada (berosilasi tanpa batas)"
    else:
        hasil_latex, hasil_teks = _format_hasil(hasil_akhir)

    # 1. Coba pola selisih akar (bentuk tak tentu ∞ - ∞) -> rasionalisasi sekawan
    langkah_akar_selisih = _langkah_rasionalisasi(
        expr, var, titik, hasil_latex, soal_latex, hasil_teks
    )
    if langkah_akar_selisih:
        return {
            "berhasil": True,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": hasil_latex,
            "hasil_teks": hasil_teks,
            "langkah": langkah_akar_selisih,
            "error": None,
        }

    # 2. Pecahan bertingkat (samakan penyebut) dan/atau selisih akar (kalikan sekawan)
    langkah_kompleks = _langkah_pecahan_kompleks(
        expr, var, titik, hasil_latex, soal_latex, hasil_teks
    )
    if langkah_kompleks:
        return {
            "berhasil": True,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": hasil_latex,
            "hasil_teks": hasil_teks,
            "langkah": langkah_kompleks,
            "error": None,
        }

    # 2b. Hasil kali faktor akar dan faktor trigonometri resiprokal
    langkah_produk = _langkah_produk_akar_trig(
        expr,
        var,
        titik,
        hasil_akhir,
        hasil_latex,
        soal_latex,
        hasil_teks,
    )
    if langkah_produk:
        return {
            "berhasil": True,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": hasil_latex,
            "hasil_teks": hasil_teks,
            "langkah": langkah_produk,
            "error": None,
        }

    num, den = sp.fraction(sp.together(expr))
    langkah_penyebut: List[Dict[str, str]] = []
    if den != 1 and _adalah_bentuk_pecahan_bertingkat(expr, var):
        langkah_penyebut.append(
            _buat_langkah(
                "Samakan penyebut pecahan",
                "Bentuk soal berupa penjumlahan/pengurangan beberapa pecahan. Sesuai aturan dasar "
                "limit, samakan penyebut pecahan-pecahan tersebut terlebih dahulu sehingga menjadi "
                "satu pecahan. Setelah itu, limit dihitung dengan membagi pembilang dan penyebut "
                "dengan pangkat tertinggi. Bentuk satu pecahan hasil penyamaan penyebut ditunjukkan "
                "pada rumus berikut.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} "
                rf"\frac{{{sp.latex(num)}}}{{{sp.latex(den)}}}",
            )
        )

    # 3. Coba pola pecahan polinomial -> bagi pangkat tertinggi
    if den != 1:
        langkah_poli = _langkah_pecahan_polinomial(
            num, den, var, titik, hasil_akhir, hasil_latex, soal_latex, hasil_teks
        )
        if langkah_poli:
            return {
                "berhasil": True,
                "jenis": "Limit Tak Hingga",
                "soal_latex": soal_latex,
                "hasil_latex": hasil_latex,
                "hasil_teks": hasil_teks,
                "langkah": langkah_penyebut + langkah_poli,
                "error": None,
            }

        # 3. Coba pola pecahan dengan akar (mis. sqrt(4x^2+1)/(x-3))
        langkah_pecahan_ak = _langkah_pecahan_akar(
            num, den, var, titik, hasil_latex, soal_latex, hasil_teks
        )
        if langkah_pecahan_ak:
            return {
                "berhasil": True,
                "jenis": "Limit Tak Hingga",
                "soal_latex": soal_latex,
                "hasil_latex": hasil_latex,
                "hasil_teks": hasil_teks,
                "langkah": langkah_pecahan_ak,
                "error": None,
            }

    # 4. Kasus trigonometri di tak hingga (substitusi resiprokal, Teorema Apit, atau osilasi)
    if _mengandung_trig(expr):
        langkah_trig = _langkah_trig_resiprokal(
            expr, var, titik, hasil_akhir, hasil_latex, hasil_teks, soal_latex
        )
        if langkah_trig is None:
            langkah_trig = _langkah_trig_terbatas(
                expr, var, titik, hasil_akhir, hasil_latex, hasil_teks, soal_latex
            )
        if langkah_trig is None and _mengandung_accum_bounds(hasil_akhir):
            langkah_trig = _langkah_trig_osilasi(
                expr, var, titik, hasil_latex, hasil_teks, soal_latex
            )
            langkah_trig.append(
                _langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks)
            )
        if langkah_trig is None and hasil_akhir == 0 and den != 1:
            langkah_trig = [
                _buat_langkah(
                    "Kenali bentuk limit trigonometri di tak hingga",
                    f"Pembilang {_teks_expr(num)} tidak tumbuh lebih cepat daripada penyebut "
                    f"{_teks_expr(den)} saat {var} menuju {titik_teks}. Karena fungsi trigonometri "
                    "bernilai terbatas, bagian yang menentukan adalah perbandingan pertumbuhan "
                    "pembilang dan penyebut. Selanjutnya dapat digunakan Teorema Apit.",
                    rf"{soal_latex}",
                ),
                _buat_langkah(
                    "Terapkan Teorema Apit",
                    "Fungsi trigonometri selalu berada di antara -1 dan 1, sedangkan penyebut "
                    f"membesar tanpa batas saat {var} menuju {titik_teks}. Jadi hasil bagi tersebut "
                    "diapit oleh dua fungsi yang sama-sama menuju 0.",
                    rf"\frac{{-1}}{{\left|{sp.latex(den)}\right|}} \le "
                    rf"\frac{{{sp.latex(expr)}}}{{1}} \le "
                    rf"\frac{{1}}{{\left|{sp.latex(den)}\right|}}",
                ),
                _buat_langkah(
                    "Substitusi nilai tak hingga",
                    "Kedua batas pengapit menuju 0, sehingga menurut Teorema Apit limit fungsinya "
                    f"juga 0. Diperoleh nilai limit {hasil_teks}.",
                    rf"{soal_latex} = 0",
                ),
                _langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks),
            ]
        if langkah_trig is None:
            langkah_trig = [
                _buat_langkah(
                    "Analisis perilaku trigonometri di tak hingga",
                    f"Fungsi trigonometri di dalam ekspresi berosilasi saat {var} menuju "
                    f"{titik_teks}. Periksa apakah suku trigonometri terbatas dapat diabaikan "
                    "dibandingkan suku dominan atau apakah osilasinya menghasilkan limit yang tidak ada.",
                    rf"{soal_latex}",
                ),
                _buat_langkah(
                    "Evaluasi limit secara simbolik",
                    f"Setelah menganalisis suku dominan dan keterbatasan fungsi trigonometri, "
                    f"diperoleh nilai limit {hasil_teks}.",
                    rf"{soal_latex} = {hasil_latex}",
                ),
                _langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks),
            ]
        return {
            "berhasil": True,
            "jenis": "Limit Tak Hingga",
            "soal_latex": soal_latex,
            "hasil_latex": hasil_latex,
            "hasil_teks": hasil_teks,
            "langkah": langkah_trig,
            "error": None,
        }

    # 5. Fallback umum (polinomial tunggal, eksponensial, logaritma, dll.)
    langkah = [
        _buat_langkah(
            "Analisis suku dominan saat menuju tak hingga",
            f"Perhatikan suku dengan pertumbuhan paling cepat ketika {var} → {titik_teks}. Suku inilah yang "
            "menentukan perilaku fungsi untuk nilai variabel yang sangat besar. Langkah berikutnya adalah "
            "menyederhanakan ekspresi berdasarkan suku dominan tersebut lalu mengevaluasi limitnya.",
            rf"{soal_latex}",
        ),
        _buat_langkah(
            "Substitusi nilai tak hingga dan evaluasi",
            "Berdasarkan penyederhanaan simbolik setelah substitusi nilai tak hingga, diperoleh nilai "
            f"limit {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
            rf"{soal_latex} = {hasil_latex}",
        ),
    ]
    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    return {
        "berhasil": True,
        "jenis": "Limit Tak Hingga",
        "soal_latex": soal_latex,
        "hasil_latex": hasil_latex,
        "hasil_teks": hasil_teks,
        "langkah": langkah,
        "error": None,
    }
