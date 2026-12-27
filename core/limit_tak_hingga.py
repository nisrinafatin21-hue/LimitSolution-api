"""Solver dan generator langkah penyelesaian untuk Limit Fungsi di Tak Hingga."""

from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy.calculus.util import AccumBounds

from .parser import parse_ekspresi, parse_nilai_pendekatan


def _di_luar_bilangan_real(nilai: sp.Expr) -> bool:
    """Mendeteksi hasil limit yang kompleks atau bercabang di luar bilangan real."""
    if getattr(nilai, "has", lambda *_: False)(sp.I):
        return True
    if nilai is sp.oo or nilai is -sp.oo or nilai is sp.zoo or nilai is sp.nan:
        return False
    return getattr(nilai, "is_real", None) is False


def _buat_langkah(judul: str, penjelasan: str, rumus_latex: str) -> Dict[str, str]:
    return {
        "judul": judul,
        "penjelasan": penjelasan,
        "rumus_latex": rumus_latex,
    }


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
        f"Jadi, nilai limit fungsi tersebut adalah {hasil_teks}.",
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

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Identifikasi bentuk tak tentu ∞ − ∞",
            f"Saat {var} → {titik_teks}, kedua suku masing-masing membesar menuju ∞ sehingga selisihnya "
            "menghasilkan bentuk tak tentu ∞ − ∞.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \left({eksp_awal_latex}\right) \longrightarrow \infty - \infty",
        ),
        _buat_langkah(
            "Kalikan dengan bentuk sekawan",
            "Kalikan pembilang dan penyebut dengan sekawannya. Identitas (A − B)(A + B) = A² − B² "
            "akan digunakan pada langkah berikutnya.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} "
            rf"\left({eksp_awal_latex}\right) \cdot \frac{{{sp.latex(sekawan_expr)}}}{{{sp.latex(sekawan_expr)}}}",
        ),
        _buat_langkah(
            "Sederhanakan hasil perkalian sekawan",
            "Gunakan identitas (A − B)(A + B) = A² − B² pada pembilang, lalu gabungkan penyebutnya "
            "sehingga diperoleh bentuk pecahan yang lebih sederhana.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_raw)}}}{{{sp.latex(den_raw)}}}",
        ),
    ]

    info_deg = _derajat_dominan_polinomial(num_raw, var)
    if info_deg is not None and info_deg[0] >= 1:
        p = info_deg[0]
        pembagi_label = f"{var}^{p}" if p > 1 else f"{var}"
        norm_num = _normalisasi_tak_hingga(num_raw, var, p, titik)
        norm_den = _normalisasi_tak_hingga(den_raw, var, p, titik)

        if norm_num is not None and norm_den is not None:
            num_bagi, batas_num = norm_num
            den_bagi, batas_den = norm_den
            if titik is -sp.oo:
                catatan_arah = (
                    f"Karena {var} → −∞ (negatif), berlaku √({var}²) = |{var}| = −{var}; "
                    "tanda ini ikut diperhitungkan saat membagi."
                )
            else:
                catatan_arah = f"Karena {var} → +∞ (positif), berlaku √({var}²) = {var}."

            langkah.append(
                _buat_langkah(
                    f"Bagi pembilang dan penyebut dengan {pembagi_label}",
                    f"Bagi pembilang dan penyebut dengan {pembagi_label}. {catatan_arah} "
                    f"Suku yang berbentuk konstanta/{var}ⁿ akan menuju 0 saat {var} → {titik_teks}.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
                )
            )

            if batas_den != 0:
                langkah.append(
                    _buat_langkah(
                        "Substitusi nilai tak hingga",
                        f"Substitusi {var} → {titik_teks} ke bentuk yang sudah disederhanakan. "
                        f"Semua suku yang memuat 1/{var} atau pangkatnya menuju 0, sehingga "
                        f"pembilang menuju {batas_num} dan penyebut menuju {batas_den}.",
                        rf"\lim_{{{var_latex} \to {titik_latex}}} "
                        rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
                        rf"= \frac{{{sp.latex(batas_num)}}}{{{sp.latex(batas_den)}}} = {hasil_latex}",
                    )
                )
            else:
                langkah.append(
                    _buat_langkah(
                        "Substitusi nilai tak hingga",
                        f"Substitusi {var} → {titik_teks} ke bentuk yang sudah disederhanakan untuk "
                        "memperoleh nilai limit.",
                        rf"\lim_{{{var_latex} \to {titik_latex}}} "
                        rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} = {hasil_latex}",
                    )
                )

            langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
            return langkah

    if titik is -sp.oo:
        catatan_arah = (
            f"Karena {var} → −∞ (negatif), berlaku √({var}²) = |{var}| = −{var}."
        )
    else:
        catatan_arah = f"Karena {var} → +∞ (positif), berlaku √({var}²) = {var}."

    langkah.append(
        _buat_langkah(
            "Substitusi nilai tak hingga",
            f"Setelah bentuk sekawan disederhanakan, substitusikan {var} → {titik_teks}. "
            f"{catatan_arah} Suku yang menuju 0 dihilangkan sehingga diperoleh nilai limit {hasil_teks}.",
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
            f"Derajat tertinggi pembilang adalah {deg_num} (koefisien utama {lc_num}) "
            f"dan derajat tertinggi penyebut adalah {deg_den} (koefisien utama {lc_den}).",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}}",
        ),
        _buat_langkah(
            f"Bagi pembilang dan penyebut dengan {pembagi_label}",
            f"Bagi setiap suku pada pembilang dan penyebut dengan pangkat tertinggi ({pembagi_label}). "
            f"Saat {var} → {titik_teks}, suku yang memuat 1/{var} atau pangkatnya menuju 0.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
        ),
    ]

    if deg_num < deg_den:
        penjelasan_substitusi = (
            f"Substitusi {var} → {titik_teks}: pembilang menuju 0 sedangkan penyebut menuju "
            f"koefisien utamanya, yaitu {lc_den}."
        )
        rumus_substitusi = (
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
            rf"= \frac{{0}}{{{sp.latex(lc_den)}}} = {hasil_latex}"
        )
    elif deg_num == deg_den:
        penjelasan_substitusi = (
            f"Substitusi {var} → {titik_teks}: semua suku yang memuat 1/{var} menghilang, sehingga "
            "limitnya adalah perbandingan koefisien pangkat tertinggi."
        )
        rumus_substitusi = (
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
            rf"= \frac{{{sp.latex(lc_num)}}}{{{sp.latex(lc_den)}}} = {hasil_latex}"
        )
    else:
        penjelasan_substitusi = (
            f"Substitusi {var} → {titik_teks}: pembilang menuju konstanta tak nol sedangkan penyebut "
            f"menuju 0, sehingga nilai limitnya {hasil_teks} dengan tanda sesuai suku dominan."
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

    if titik is -sp.oo:
        catatan_tanda = (
            f"Perhatikan bahwa saat {var} → −∞ (negatif), nilai √({var}²) = |{var}| = −{var}. "
            f"Jadi saat memasukkan pembagi 1/{var} ke dalam akar atau mengeluarkan {var}² dari akar, tanda negatif muncul."
        )
    else:
        catatan_tanda = (
            f"Karena {var} → +∞ (positif), berlaku √({var}²) = |{var}| = {var}. "
            "Keluarkan faktor pangkat tertinggi dari dalam akar, lalu bagi pembilang dan penyebut."
        )

    langkah: List[Dict[str, str]] = [
        _buat_langkah(
            "Identifikasi bentuk pecahan dengan akar",
            catatan_tanda,
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}}",
        )
    ]

    deg_num = _derajat_pertumbuhan(num, var)
    deg_den = _derajat_pertumbuhan(den, var)
    p = max(deg_num, deg_den) if deg_num is not None and deg_den is not None else None

    if p is not None and p >= 1:
        norm_num = _normalisasi_tak_hingga(num, var, p, titik)
        norm_den = _normalisasi_tak_hingga(den, var, p, titik)
        if norm_num is not None and norm_den is not None:
            num_bagi, batas_num = norm_num
            den_bagi, batas_den = norm_den
            pembagi_label = f"{var}^{p}" if p > 1 else f"{var}"
            langkah.append(
                _buat_langkah(
                    f"Bagi pembilang dan penyebut dengan {pembagi_label}",
                    f"Bagi pembilang dan penyebut dengan pangkat tertinggi, yaitu {pembagi_label}. "
                    f"Suku yang memuat 1/{var} atau pangkatnya akan menuju 0 saat {var} → {titik_teks}.",
                    rf"\lim_{{{var_latex} \to {titik_latex}}} "
                    rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}}",
                )
            )
            if batas_den != 0:
                langkah.append(
                    _buat_langkah(
                        "Substitusi nilai tak hingga",
                        f"Substitusi {var} → {titik_teks} ke bentuk yang sudah disederhanakan. "
                        f"Pembilang menuju {batas_num} dan penyebut menuju {batas_den}.",
                        rf"\lim_{{{var_latex} \to {titik_latex}}} "
                        rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} "
                        rf"= \frac{{{sp.latex(batas_num)}}}{{{sp.latex(batas_den)}}} = {hasil_latex}",
                    )
                )
            else:
                langkah.append(
                    _buat_langkah(
                        "Substitusi nilai tak hingga",
                        f"Substitusi {var} → {titik_teks} ke bentuk yang sudah disederhanakan untuk "
                        "memperoleh nilai limit.",
                        rf"\lim_{{{var_latex} \to {titik_latex}}} "
                        rf"\frac{{{sp.latex(num_bagi)}}}{{{sp.latex(den_bagi)}}} = {hasil_latex}",
                    )
                )
            langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
            return langkah

    langkah.append(
        _buat_langkah(
            "Substitusi nilai tak hingga",
            f"Setelah membagi pembilang dan penyebut dengan pangkat dominan, substitusikan "
            f"{var} → {titik_teks}. Suku yang menuju 0 dihilangkan sehingga diperoleh nilai limit {hasil_teks}.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} "
            rf"\frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} = {hasil_latex}",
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
    soal_latex = rf"\lim_{{{var_latex} \to {titik_latex}}} \left({sp.latex(expr)}\right)"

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

    num, den = sp.fraction(sp.together(expr))

    # 2. Coba pola pecahan polinomial -> bagi pangkat tertinggi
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
                "langkah": langkah_poli,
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

    # 4. Kasus trigonometri di tak hingga (Teorema Apit atau osilasi)
    if _mengandung_trig(expr):
        if isinstance(hasil_akhir, AccumBounds):
            langkah = [
                _buat_langkah(
                    "Evaluasi perilaku osilasi",
                    f"Saat {var} → {titik_teks}, fungsi trigonometri terus berosilasi sehingga tidak menuju satu nilai tetap.",
                    rf"{soal_latex} = {hasil_latex}",
                )
            ]
        elif hasil_akhir == 0 and den != 1:
            langkah = [
                _buat_langkah(
                    "Terapkan Teorema Apit (Squeeze Theorem)",
                    "Fungsi sinus/kosinus selalu terbatas pada interval [−1, 1], sedangkan penyebut membesar tanpa batas.",
                    rf"\frac{{-1}}{{|{sp.latex(den)}|}} \le \frac{{{sp.latex(num)}}}{{|{sp.latex(den)}|}} \le \frac{{1}}{{|{sp.latex(den)}|}}",
                ),
                _buat_langkah(
                    "Ambil limit di kedua batas",
                    f"Saat {var} → {titik_teks}, batas kiri dan batas kanan sama-sama menuju 0, sehingga limit fungsi bernilai 0.",
                    rf"{soal_latex} = 0",
                ),
            ]
        else:
            langkah = [
                _buat_langkah(
                    "Evaluasi limit fungsi trigonometri di tak hingga",
                    "Gunakan sifat keterbatasan fungsi trigonometri dan analisis simbolik untuk menentukan nilainya.",
                    rf"{soal_latex} = {hasil_latex}",
                )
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

    # 5. Fallback umum (polinomial tunggal, eksponensial, logaritma, dll.)
    langkah = [
        _buat_langkah(
            "Analisis suku dominan saat menuju tak hingga",
            f"Perhatikan suku dengan pertumbuhan paling cepat ketika {var} → {titik_teks}.",
            rf"{soal_latex}",
        ),
        _buat_langkah(
            "Substitusi nilai tak hingga dan evaluasi",
            "Berdasarkan penyederhanaan simbolik setelah substitusi nilai tak hingga, diperoleh:",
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
