"""Solver dan generator langkah penyelesaian untuk Limit Fungsi Trigonometri."""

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


def _buat_langkah(judul: str, penjelasan: str, rumus_latex: str) -> Dict[str, str]:
    return {
        "judul": judul,
        "penjelasan": penjelasan,
        "rumus_latex": rumus_latex,
    }


def _teks_expr(expr: sp.Expr) -> str:
    """Representasi teks biasa yang mudah dibaca untuk penjelasan langkah."""
    return sp.sstr(expr).replace("**", "^").replace("*", "·")


def _teks_titik(titik: sp.Expr) -> str:
    """Representasi teks titik pendekatan untuk penjelasan langkah."""
    if titik is sp.oo:
        return "∞"
    if titik is -sp.oo:
        return "−∞"
    teks = _teks_expr(titik).replace("pi", "π")
    if teks.startswith("-"):
        teks = "−" + teks[1:]
    return teks


def _langkah_hasil_akhir(
    soal_latex: str,
    hasil_latex: str,
    hasil_teks: str,
) -> Dict[str, str]:
    return _buat_langkah(
        "Hasil akhir",
        "Semua manipulasi trigonometri dan evaluasi pada langkah-langkah sebelumnya telah selesai. "
        f"Jadi, nilai limit fungsi tersebut adalah {hasil_teks}.",
        rf"\boxed{{{soal_latex} = {hasil_latex}}}",
    )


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


def _format_jumlah_latex(daftar_ekspresi: List[sp.Expr]) -> str:
    """Menggabungkan daftar suku ke LaTeX dengan tanda '+'/'-' yang rapi."""
    bagian: List[str] = []
    for idx, expr in enumerate(daftar_ekspresi):
        negatif = expr.as_coeff_Mul()[0].is_negative
        abs_latex = sp.latex(-expr if negatif else expr)
        if idx == 0:
            bagian.append(f"-{abs_latex}" if negatif else abs_latex)
        else:
            bagian.append(f"- {abs_latex}" if negatif else f"+ {abs_latex}")
    return " ".join(bagian)


def _substitusi_aman(expr: sp.Expr, var: sp.Symbol, titik: sp.Expr) -> Optional[sp.Expr]:
    """Mencoba substitusi langsung; mengembalikan None jika tak tentu/tak terdefinisi."""
    try:
        nilai = sp.simplify(expr.subs(var, titik))
    except Exception:
        return None
    if nilai in (sp.nan, sp.zoo, sp.oo, -sp.oo) or nilai.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    return nilai


def _cek_bentuk_nol_per_nol(num: sp.Expr, den: sp.Expr, var: sp.Symbol, titik: sp.Expr) -> bool:
    """Memeriksa apakah substitusi langsung menghasilkan 0/0."""
    n_val = _substitusi_aman(num, var, titik)
    d_val = _substitusi_aman(den, var, titik)
    return n_val == 0 and d_val == 0


def _adalah_bentuk_pecahan_bertingkat(expr: sp.Expr, var: sp.Symbol) -> bool:
    """True jika expr adalah penjumlahan/pengurangan dari sedikitnya dua pecahan."""
    if not isinstance(expr, sp.Add):
        return False
    jumlah_pecahan = 0
    for suku in expr.args:
        if suku.has(var) and sp.fraction(suku)[1] != 1:
            jumlah_pecahan += 1
    return jumlah_pecahan >= 2


def _ganti_identitas_cos(expr: sp.Expr) -> Tuple[sp.Expr, Optional[str]]:
    """Menerapkan identitas trigonometri umum untuk bentuk 0/0 yang memuat cos."""
    a = sp.Wild("a")
    penjelasan: List[str] = []
    hasil = expr

    if hasil.has(sp.cos):
        def _ubah_suku(node: sp.Expr) -> sp.Expr:
            if isinstance(node, sp.Add):
                # Pola cos(A) - cos(B) = -2 sin((A+B)/2) sin((A-B)/2)
                suku_cos_pos = []
                suku_cos_neg = []
                sisa = []
                for t in node.args:
                    if isinstance(t, sp.cos):
                        suku_cos_pos.append(t)
                    elif t.is_Mul and t.args[0] == -1 and len(t.args) == 2 and isinstance(t.args[1], sp.cos):
                        suku_cos_neg.append(t.args[1])
                    else:
                        sisa.append(t)
                if len(suku_cos_pos) == 1 and len(suku_cos_neg) == 1 and not sisa:
                    u = suku_cos_pos[0].args[0]
                    v = suku_cos_neg[0].args[0]
                    penjelasan.append(
                        f"Bentuk khusus cos({_teks_expr(u)}) - cos({_teks_expr(v)}) diubah dulu dengan "
                        "identitas selisih kosinus: cos(A) - cos(B) = -2 sin((A+B)/2) sin((A-B)/2)."
                    )
                    return -2 * sp.sin((u + v) / 2) * sp.sin((u - v) / 2)

                # Pola 1 - cos(u) atau cos(u) - 1
                if len(node.args) == 2:
                    if 1 in node.args:
                        lain = [t for t in node.args if t != 1][0]
                        cocok = lain.match(-sp.cos(a))
                        if cocok:
                            u = cocok[a]
                            penjelasan.append(
                                f"Bentuk khusus 1 - cos({_teks_expr(u)}) diubah dulu dengan identitas "
                                f"setengah sudut: 1 - cos({_teks_expr(u)}) = "
                                f"2 sin²({_teks_expr(sp.simplify(u / 2))})."
                            )
                            return 2 * sp.sin(u / 2) ** 2
                    if -1 in node.args:
                        lain = [t for t in node.args if t != -1][0]
                        cocok = lain.match(sp.cos(a))
                        if cocok:
                            u = cocok[a]
                            penjelasan.append(
                                f"Bentuk khusus cos({_teks_expr(u)}) - 1 diubah dulu dengan identitas "
                                f"setengah sudut: cos({_teks_expr(u)}) - 1 = "
                                f"-2 sin²({_teks_expr(sp.simplify(u / 2))})."
                            )
                            return -2 * sp.sin(u / 2) ** 2
            return node

        hasil = hasil.replace(lambda n: isinstance(n, sp.Add), _ubah_suku)

    def _ubah_pythagoras(node: sp.Expr) -> sp.Expr:
        if isinstance(node, sp.Add) and len(node.args) == 2 and 1 in node.args:
            lain = [t for t in node.args if t != 1][0]
            cocok = lain.match(-(sp.cos(a) ** 2))
            if cocok:
                u = cocok[a]
                penjelasan.append(
                    f"Bentuk khusus 1 - cos²({_teks_expr(u)}) diubah dulu dengan identitas Pythagoras: "
                    f"1 - cos²({_teks_expr(u)}) = sin²({_teks_expr(u)})."
                )
                return sp.sin(u) ** 2
        return node

    hasil = hasil.replace(lambda n: isinstance(n, sp.Add), _ubah_pythagoras)

    if hasil != expr and penjelasan:
        return hasil, " ".join(dict.fromkeys(penjelasan))
    return expr, None


def _bisa_pakai_ekuivalensi_sin_tan(
    num: sp.Expr,
    den: sp.Expr,
    var: sp.Symbol,
) -> Optional[Tuple[sp.Expr, sp.Expr, sp.Expr]]:
    """Menerapkan ekuivalensi perkalian sin(k*u) -> k*u dan tan(k*u) -> k*u saat u -> 0.

    Hanya menerima bentuk perkalian/perpangkatan murni dari konstanta, var,
    sin(k*var), tan(k*var), atau faktor yang nilainya konstanta tak nol saat var = 0.
    """
    def _ganti_faktor(eksp: sp.Expr) -> Optional[Tuple[sp.Expr, bool]]:
        faktor_list = sp.Mul.make_args(eksp)
        baru = []
        ada_trig = False
        for f in faktor_list:
            basis, pangkat = f.as_base_exp()
            if isinstance(basis, (sp.sin, sp.tan)) and pangkat.is_Integer and pangkat > 0:
                arg = basis.args[0]
                if arg.subs(var, 0) == 0 and arg.is_polynomial(var) and sp.Poly(arg, var).degree() == 1:
                    baru.append(arg**pangkat)
                    ada_trig = True
                    continue
            if basis == var or not f.has(var):
                baru.append(f)
                continue
            nilai_nol = _substitusi_aman(f, var, sp.Integer(0))
            if nilai_nol is not None and nilai_nol != 0:
                baru.append(nilai_nol)
                continue
            return None
        return sp.Mul(*baru), ada_trig

    res_n = _ganti_faktor(num)
    res_d = _ganti_faktor(den)
    if res_n is None or res_d is None:
        return None
    n_baru, trig_n = res_n
    d_baru, trig_d = res_d
    if not (trig_n or trig_d):
        return None
    hasil = sp.simplify(n_baru / d_baru)
    if hasil.has(var):
        return None
    return n_baru, d_baru, hasil


def _ekstrak_selisih_akar_hingga(
    expr: sp.Expr,
    var: sp.Symbol,
) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    """Mencari bentuk A - B dengan tanda suku apa adanya untuk limit hingga."""
    if not isinstance(expr, sp.Add):
        return None
    suku_pos: List[sp.Expr] = []
    suku_neg: List[sp.Expr] = []
    for suku in expr.args:
        koef, _ = suku.as_coeff_Mul()
        if koef.is_negative:
            suku_neg.append(-suku)
        else:
            suku_pos.append(suku)
    if suku_pos and suku_neg:
        a = sp.Add(*suku_pos)
        b = sp.Add(*suku_neg)
        if a.has(sp.Pow, lambda n: n.exp == sp.Rational(1, 2)) or b.has(
            sp.Pow, lambda n: n.exp == sp.Rational(1, 2)
        ):
            return a, b
    return None


def _langkah_sekawan_hingga(
    num: sp.Expr,
    den: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    hasil_latex: str,
    soal_latex: str,
    hasil_teks: str,
) -> Optional[List[Dict[str, str]]]:
    """Langkah merasionalisasi selisih akar untuk bentuk 0/0 di titik berhingga."""
    pasangan_num = _ekstrak_selisih_akar_hingga(num, var)
    pasangan_den = _ekstrak_selisih_akar_hingga(den, var)
    if pasangan_num is not None:
        a, b = pasangan_num
        letak = "pembilang"
    elif pasangan_den is not None:
        a, b = pasangan_den
        letak = "penyebut"
    else:
        return None

    try:
        if sp.simplify((a - b).subs(var, titik)) != 0:
            return None
    except Exception:
        return None

    sekawan = a + b
    a2b2 = sp.expand(a**2 - b**2)
    if letak == "pembilang":
        num_s = a2b2
        den_s = sp.Mul(den, sekawan)
        intermediate_latex = rf"\frac{{{sp.latex(num_s)}}}{{{sp.latex(den_s)}}}"
    else:
        num_s = sp.Mul(num, sekawan)
        den_s = a2b2
        intermediate_latex = rf"\frac{{{sp.latex(num_s)}}}{{{sp.latex(den_s)}}}"

    try:
        rasio = sp.cancel(num_s / den_s)
        nilai = sp.simplify(rasio.subs(var, titik))
    except Exception:
        return None
    if not getattr(nilai, "is_finite", False) or nilai in (sp.nan, sp.zoo):
        return None

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _teks_titik(titik)
    return [
        _buat_langkah(
            "Kalikan dengan bentuk sekawan",
            f"Substitusi langsung menghasilkan 0/0 karena {letak} memuat selisih akar "
            f"{_teks_expr(a - b)} yang bernilai 0 di {var} = {titik_teks}. Sesuai aturan dasar "
            "limit untuk bentuk akar, kalikan pembilang dan penyebut dengan sekawan A + B, yaitu "
            f"{_teks_expr(sekawan)}. Perkalian dengan bentuk yang sama pada pembilang dan penyebut "
            "tidak mengubah nilai limit. Langkah berikutnya adalah menyederhanakan hasilnya dengan "
            "identitas (A − B)(A + B) = A² − B².",
            rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} "
            rf"\cdot \frac{{{sp.latex(sekawan)}}}{{{sp.latex(sekawan)}}}",
        ),
        _buat_langkah(
            "Sederhanakan hasil perkalian sekawan",
            f"Gunakan identitas (A − B)(A + B) = A² − B². Bagian {letak} yang memuat selisih akar "
            f"menjadi {_teks_expr(a2b2)}, sedangkan bagian lainnya memuat sekawan "
            f"{_teks_expr(sekawan)}. Faktor yang sama pada pembilang dan penyebut akan dicoret pada "
            "langkah berikutnya.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} {intermediate_latex}",
        ),
        _buat_langkah(
            "Sederhanakan bentuk hasil sekawan",
            f"Coret faktor yang sama pada pembilang dan penyebut. Bentuk limit menjadi "
            f"{_teks_expr(rasio)} sehingga tidak lagi berupa bentuk tak tentu 0/0. Langkah "
            "berikutnya adalah mensubstitusikan nilai {var} = {titik_teks} secara langsung.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} {sp.latex(rasio)}",
        ),
        _buat_langkah(
            "Substitusi langsung",
            f"Substitusikan {var} = {titik_teks} ke bentuk yang sudah disederhanakan. Hasilnya "
            f"adalah bilangan terdefinisi {hasil_teks}, sehingga limitnya dapat ditentukan. "
            "Langkah terakhir adalah menuliskan kesimpulan.",
            rf"\lim_{{{var_latex} \to {titik_latex}}} {sp.latex(rasio)} = {sp.latex(nilai)}",
        ),
        _langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks),
    ]


def _langkah_lhopital(
    num: sp.Expr,
    den: sp.Expr,
    var: sp.Symbol,
    titik: sp.Expr,
    maks_iterasi: int = 5,
) -> List[Dict[str, str]]:
    """Menyusun langkah Aturan L'Hôpital untuk bentuk tak tentu 0/0 yang lebih kompleks."""
    langkah: List[Dict[str, str]] = []
    n_cur, d_cur = num, den
    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _teks_titik(titik)

    for i in range(1, maks_iterasi + 1):
        n_tur = sp.simplify(sp.diff(n_cur, var))
        d_tur = sp.simplify(sp.diff(d_cur, var))
        if d_tur == 0:
            break

        if i == 1:
            proses = (
                f"Substitusi langsung {var} = {titik_teks} menghasilkan bentuk tak tentu 0/0, sehingga "
                "nilai limit belum dapat ditentukan. Oleh karena itu, gunakan Aturan L'Hôpital: turunkan "
                f"pembilang dan penyebut masing-masing terhadap {var}."
            )
        else:
            proses = (
                f"Hasil turunan tahap {i - 1} masih menghasilkan bentuk tak tentu 0/0 ketika {var} = "
                f"{titik_teks} disubstitusikan. Karena itu, Aturan L'Hôpital diterapkan kembali: turunkan "
                f"pembilang dan penyebut hasil tahap sebelumnya terhadap {var}."
            )

        langkah.append(
            _buat_langkah(
                f"Terapkan Aturan L'Hôpital (tahap {i})",
                f"{proses} Langkah berikutnya adalah mengevaluasi limit dari hasil turunan ini; bila masih "
                "berbentuk 0/0, turunkan sekali lagi.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(n_tur)}}}{{{sp.latex(d_tur)}}}",
            )
        )

        nilai = _substitusi_aman(n_tur / d_tur, var, titik)
        if nilai is not None:
            n_nilai = sp.simplify(n_tur.subs(var, titik))
            d_nilai = sp.simplify(d_tur.subs(var, titik))
            teks_nilai = _teks_expr(nilai)
            langkah.append(
                _buat_langkah(
                    "Substitusi langsung hasil turunan",
                    f"Substitusikan {var} = {titik_teks} ke hasil turunan tahap {i}. Hasilnya bukan lagi "
                    f"bentuk tak tentu, sehingga proses dapat dihentikan dan diperoleh nilai {teks_nilai}. "
                    f"Jadi, nilai limit fungsi tersebut adalah {teks_nilai}.",
                    rf"\boxed{{\frac{{{sp.latex(n_nilai)}}}{{{sp.latex(d_nilai)}}} = {sp.latex(nilai)}}}",
                )
            )
            return langkah

        if not _cek_bentuk_nol_per_nol(n_tur, d_tur, var, titik):
            break
        n_cur, d_cur = n_tur, d_tur

    return langkah


def selesaikan_limit_trigonometri(
    ekspresi_str: str,
    titik_str: str = "0",
    variabel_str: str = "x",
) -> Dict[str, Any]:
    """Menyelesaikan limit fungsi trigonometri secara langkah demi langkah."""
    try:
        expr, var = parse_ekspresi(ekspresi_str, variabel=variabel_str)
        titik = parse_nilai_pendekatan(titik_str, mode="trigonometri")
    except ValueError as err:
        return {
            "berhasil": False,
            "jenis": "Limit Hingga & Trigonometri",
            "soal_latex": "",
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": str(err),
        }

    var_latex = sp.latex(var)
    titik_latex = sp.latex(titik)
    titik_teks = _teks_titik(titik)
    soal_latex = buat_soal_latex_asli(
        ekspresi_str, var_latex, titik_latex
    ) or rf"\lim_{{{var_latex} \to {titik_latex}}} \left({sp.latex(expr)}\right)"

    # Periksa limit kiri dan kanan untuk mendeteksi limit dua arah yang tidak ada
    try:
        if titik in (sp.oo, -sp.oo):
            hasil_akhir = sp.limit(expr, var, titik)
        else:
            limit_kanan = sp.limit(expr, var, titik, dir="+")
            limit_kiri = sp.limit(expr, var, titik, dir="-")
            if limit_kanan == limit_kiri:
                hasil_akhir = limit_kanan
            else:
                kr_latex, kr_teks = _format_hasil(limit_kiri)
                kn_latex, kn_teks = _format_hasil(limit_kanan)
                langkah = [
                    _buat_langkah(
                        "Periksa limit kiri dan limit kanan",
                        f"Untuk memastikan apakah limit di {var} = {titik_teks} ada, hitung nilai pendekatan "
                        "dari kiri dan dari kanan secara terpisah. Jika kedua nilai tersebut berbeda, limit "
                        "dua arah tidak ada. Hasil perbandingan keduanya ditunjukkan pada rumus di bawah; "
                        "langkah berikutnya adalah menyimpulkan hasil perbandingan tersebut.",
                        rf"\lim_{{{var_latex} \to {titik_latex}^-}} = {kr_latex}, \quad "
                        rf"\lim_{{{var_latex} \to {titik_latex}^+}} = {kn_latex}",
                    ),
                    _buat_langkah(
                        "Kesimpulan",
                        f"Karena limit kiri ({kr_teks}) berbeda dengan limit kanan ({kn_teks}), kedua sisi "
                        "tidak menuju nilai yang sama. Jadi, limit dua arah fungsi tersebut tidak ada.",
                        r"\text{Limit tidak ada}",
                    ),
                ]
                return {
                    "berhasil": True,
                    "jenis": "Limit Hingga & Trigonometri",
                    "soal_latex": soal_latex,
                    "hasil_latex": r"\text{Tidak ada}",
                    "hasil_teks": "Tidak ada",
                    "langkah": langkah,
                    "error": None,
                }
    except Exception as exc:
        return {
            "berhasil": False,
            "jenis": "Limit Hingga & Trigonometri",
            "soal_latex": soal_latex,
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": f"Gagal menghitung limit secara simbolik: {exc}",
        }

    if isinstance(hasil_akhir, sp.Limit):
        return {
            "berhasil": False,
            "jenis": "Limit Hingga & Trigonometri",
            "soal_latex": soal_latex,
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": "Limit tidak dapat dievaluasi secara simbolik.",
        }
    if _di_luar_bilangan_real(hasil_akhir):
        return {
            "berhasil": False,
            "jenis": "Limit Hingga & Trigonometri",
            "soal_latex": soal_latex,
            "hasil_latex": "",
            "hasil_teks": "",
            "langkah": [],
            "error": (
                "Limit berada di luar domain bilangan real karena menghasilkan bilangan kompleks. "
                f"Periksa kembali domain fungsi dan nilai pendekatan {var} → {titik_teks}."
            ),
        }

    hasil_latex, hasil_teks = _format_hasil(hasil_akhir)
    langkah: List[Dict[str, str]] = []

    if titik in (sp.oo, -sp.oo):
        if isinstance(hasil_akhir, AccumBounds):
            langkah.append(
                _buat_langkah(
                    "Evaluasi perilaku osilasi",
                    f"Saat {var} → {titik_teks}, fungsi trigonometri terus berosilasi di antara nilai-nilai "
                    "yang terbatas sehingga tidak pernah menuju satu nilai tertentu. Nilai limit karena itu "
                    "tidak ada. Langkah terakhir adalah menuliskan kesimpulan.",
                    rf"{soal_latex} = {hasil_latex}",
                )
            )
        else:
            langkah.append(
                _buat_langkah(
                    "Evaluasi limit saat menuju tak hingga",
                    f"Gunakan sifat keterbatasan fungsi trigonometri (−1 ≤ sin, cos ≤ 1) dan penyederhanaan "
                    f"simbolik untuk menentukan perilaku fungsi saat {var} → {titik_teks}. Diperoleh nilai "
                    f"limit {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
                    rf"{soal_latex} = {hasil_latex}",
                )
            )
        langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
        return {
            "berhasil": True,
            "jenis": "Limit Hingga & Trigonometri",
            "soal_latex": soal_latex,
            "hasil_latex": hasil_latex,
            "hasil_teks": hasil_teks,
            "langkah": langkah,
            "error": None,
        }

    # 1. Coba substitusi langsung
    nilai_langsung = _substitusi_aman(expr, var, titik)
    if nilai_langsung is not None and not isinstance(hasil_akhir, AccumBounds):
        if sp.simplify(nilai_langsung - hasil_akhir) == 0:
            eksp_sub_latex = sp.latex(expr.subs(var, titik))
            langkah.append(
                _buat_langkah(
                    "Substitusi langsung",
                    f"Substitusikan {var} = {titik_teks} langsung ke dalam fungsi. Nilai yang diperoleh "
                    "merupakan bilangan terdefinisi, bukan bentuk tak tentu 0/0, sehingga limit dapat "
                    "langsung dihitung dari hasil substitusi. Langkah terakhir adalah menuliskan kesimpulan.",
                    rf"{eksp_sub_latex} = {hasil_latex}",
                )
            )
            langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
            return {
                "berhasil": True,
                "jenis": "Limit Hingga & Trigonometri",
                "soal_latex": soal_latex,
                "hasil_latex": hasil_latex,
                "hasil_teks": hasil_teks,
                "langkah": langkah,
                "error": None,
            }

    # 2. Pecah menjadi pembilang dan penyebut
    num, den = sp.fraction(sp.together(expr))
    if den != 1 and _adalah_bentuk_pecahan_bertingkat(expr, var):
        langkah.append(
            _buat_langkah(
                "Samakan penyebut pecahan",
                "Bentuk soal berupa penjumlahan/pengurangan beberapa pecahan trigonometri. Sesuai "
                "aturan dasar limit, samakan penyebutnya terlebih dahulu sehingga menjadi satu "
                "pecahan. Setelah menjadi satu pecahan, bentuk khusus diubah dengan identitas "
                "trigonometri lalu diselesaikan memakai rumus dasar limit trigonometri. Bentuk hasil "
                "penyamaan penyebut ditunjukkan pada rumus berikut.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}}",
            )
        )
    if _cek_bentuk_nol_per_nol(num, den, var, titik):
        langkah.append(
            _buat_langkah(
                "Uji substitusi langsung",
                f"Substitusi langsung {var} = {titik_teks} membuat pembilang bernilai 0 dan penyebut juga "
                "bernilai 0. Bentuk 0/0 adalah bentuk tak tentu, sehingga nilai limit tidak dapat diperoleh "
                "hanya dengan mengganti variabel. Langkah berikutnya adalah mengubah bentuk khusus "
                "terlebih dahulu dengan identitas trigonometri, lalu menyelesaikannya memakai rumus "
                "dasar limit trigonometri seperti lim (u → 0) sin(u)/u = 1 dan tan(u)/u = 1; bila belum "
                "cukup, Aturan L'Hôpital akan digunakan.",
                rf"\lim_{{{var_latex} \to {titik_latex}}} \frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} "
                r"\longrightarrow \frac{0}{0} \; (\text{tak tentu})",
            )
        )

        langkah_sekawan = _langkah_sekawan_hingga(
            num, den, var, titik, hasil_latex, soal_latex, hasil_teks
        )
        if langkah_sekawan:
            langkah.extend(langkah_sekawan)
            return {
                "berhasil": True,
                "jenis": "Limit Hingga & Trigonometri",
                "soal_latex": soal_latex,
                "hasil_latex": hasil_latex,
                "hasil_teks": hasil_teks,
                "langkah": langkah,
                "error": None,
            }

        kerja_num, kerja_den, kerja_var = num, den, var
        titik_kerja = titik

        # Pergeseran variabel u = x - c jika titik != 0
        if titik != 0:
            u = sp.Symbol("u" if str(var) != "u" else "v", real=True)
            num_shift = sp.simplify(sp.expand_trig(num.subs(var, u + titik)))
            den_shift = sp.simplify(sp.expand_trig(den.subs(var, u + titik)))
            if num_shift != num.subs(var, u + titik) or num.has(var - titik) or den.has(var - titik):
                label_titik = f"({titik_teks})" if titik.is_negative else titik_teks
                langkah.append(
                    _buat_langkah(
                        f"Substitusi pergeseran variabel {u} = {var} - {label_titik}",
                        f"Misalkan {u} = {var} - {label_titik}, maka {var} = {u} + {label_titik}. Saat "
                        f"{var} → {titik_teks}, variabel baru {u} → 0. Substitusi ini mengubah titik limit "
                        "menjadi 0 sehingga rumus dasar limit trigonometri dapat digunakan. Bentuk fungsi "
                        "setelah pergeseran ditunjukkan pada rumus di bawah; langkah berikutnya adalah "
                        f"menyederhanakan bentuk dalam {u} tersebut.",
                        rf"\lim_{{{sp.latex(u)} \to 0}} \frac{{{sp.latex(num_shift)}}}{{{sp.latex(den_shift)}}}",
                    )
                )
                kerja_num, kerja_den, kerja_var = num_shift, den_shift, u
                titik_kerja = sp.Integer(0)

        # Ubah tan(u) -> sin(u)/cos(u) jika berbentuk penjumlahan/pengurangan di pembilang
        if kerja_num.has(sp.tan) and kerja_num.is_Add:
            num_sin_cos = kerja_num.replace(sp.tan, lambda arg: sp.sin(arg) / sp.cos(arg))
            num_f, den_extra = sp.fraction(sp.together(num_sin_cos))
            num_faktor = sp.factor(num_f)
            num_f_id, info_extra = _ganti_identitas_cos(num_faktor)
            if info_extra:
                langkah.append(
                    _buat_langkah(
                        "Ubah tan menjadi sin/cos, faktorkan, lalu terapkan identitas",
                        "Bentuk khusus yang memuat tan diubah dulu dengan mengganti tan(u) = sin(u)/cos(u), "
                        "lalu samakan penyebut pecahan yang terbentuk dan faktorkan pembilang. Setelah itu, "
                        f"terapkan identitas trigonometri yang sesuai. {info_extra} Hasilnya adalah bentuk "
                        "perkalian sinus dan kosinus seperti pada rumus di bawah. Langkah berikutnya adalah "
                        "menerapkan rumus dasar limit trigonometri pada bentuk tersebut.",
                        rf"\lim_{{{sp.latex(kerja_var)} \to {sp.latex(titik_kerja)}}} "
                        rf"\frac{{{sp.latex(num_f_id)}}}{{{sp.latex(kerja_den * den_extra)}}}",
                    )
                )
                kerja_num, kerja_den = num_f_id, kerja_den * den_extra

        # Terapkan identitas kosinus (1-cos, cos-1, cos-cos, 1-cos^2)
        num_baru, info_n = _ganti_identitas_cos(kerja_num)
        den_baru, info_d = _ganti_identitas_cos(kerja_den)
        if info_n or info_d:
            penjelasan_id = " ".join(p for p in (info_n, info_d) if p)
            langkah.append(
                _buat_langkah(
                    "Terapkan identitas trigonometri",
                    f"{penjelasan_id} Dengan demikian bentuk khusus sudah diubah menjadi bentuk yang sesuai "
                    "rumus dasar limit trigonometri, seperti terlihat pada rumus di bawah. Langkah "
                    "berikutnya adalah menerapkan rumus dasar limit trigonometri pada bentuk tersebut; bila "
                    "belum mencukupi, Aturan L'Hôpital akan dipakai.",
                    rf"\lim_{{{sp.latex(kerja_var)} \to {sp.latex(titik_kerja)}}} "
                    rf"\frac{{{sp.latex(num_baru)}}}{{{sp.latex(den_baru)}}}",
                )
            )
            kerja_num, kerja_den = num_baru, den_baru

        # Sifat dasar lim (u -> 0) sin(u)/u = 1 dan tan(u)/u = 1
        if titik_kerja == 0:
            hasil_ekiv = _bisa_pakai_ekuivalensi_sin_tan(kerja_num, kerja_den, kerja_var)
            if hasil_ekiv is not None:
                n_ek, d_ek, nilai_ek = hasil_ekiv
                langkah.append(
                    _buat_langkah(
                        "Terapkan sifat dasar limit trigonometri",
                        "Gunakan rumus dasar limit trigonometri: lim (u → 0) sin(u)/u = 1 dan "
                        f"lim (u → 0) tan(u)/u = 1. Akibatnya, saat {kerja_var} → 0 setiap faktor "
                        f"sin(k·{kerja_var}) atau tan(k·{kerja_var}) dapat diganti dengan k·{kerja_var}, "
                        f"sedangkan faktor yang bernilai konstanta tak nol di {kerja_var} = 0 tetap "
                        f"dipertahankan. Penggantian ini mengubah bentuk menjadi ({_teks_expr(n_ek)})/"
                        f"({_teks_expr(d_ek)}) seperti pada rumus. Faktor {kerja_var} lalu saling "
                        f"menyederhanakan sehingga diperoleh nilai {hasil_teks}. Langkah terakhir adalah "
                        "menuliskan kesimpulan.",
                        rf"\lim_{{{sp.latex(kerja_var)} \to 0}} \frac{{{sp.latex(n_ek)}}}{{{sp.latex(d_ek)}}} "
                        rf"= {sp.latex(nilai_ek)}",
                    )
                )
                langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
                return {
                    "berhasil": True,
                    "jenis": "Limit Hingga & Trigonometri",
                    "soal_latex": soal_latex,
                    "hasil_latex": hasil_latex,
                    "hasil_teks": hasil_teks,
                    "langkah": langkah,
                    "error": None,
                }

            # Pecah penjumlahan di pembilang jika setiap suku memiliki limit terhingga
            if isinstance(kerja_num, sp.Add) and not isinstance(kerja_den, sp.Add):
                suku_list = [t / kerja_den for t in kerja_num.args]
                nilai_suku = []
                semua_valid = True
                for t in kerja_num.args:
                    ek = _bisa_pakai_ekuivalensi_sin_tan(t, kerja_den, kerja_var)
                    if ek is None:
                        semua_valid = False
                        break
                    nilai_suku.append(ek[2])
                if semua_valid and nilai_suku:
                    nilai_gabung_latex = _format_jumlah_latex(nilai_suku)
                    bagian_hasil = (
                        nilai_gabung_latex
                        if nilai_gabung_latex == hasil_latex
                        else rf"{nilai_gabung_latex} = {hasil_latex}"
                    )
                    langkah.append(
                        _buat_langkah(
                            "Pecah penjumlahan dan gunakan sifat dasar limit",
                            "Pisahkan pecahan menjadi beberapa suku, lalu evaluasi setiap suku satu per satu. "
                            "Setiap suku dapat dihitung dengan rumus dasar lim (u → 0) sin(u)/u = 1 dan "
                            "tan(u)/u = 1 karena limit masing-masing suku terhingga, sehingga limit jumlah "
                            "sama dengan jumlah limit suku-sukunya. Jumlahkan hasil tiap suku seperti pada "
                            f"rumus untuk memperoleh {hasil_teks}. Langkah terakhir adalah menuliskan "
                            "kesimpulan.",
                            rf"\lim_{{{sp.latex(kerja_var)} \to 0}} \left({_format_jumlah_latex(suku_list)}\right) "
                            rf"= {bagian_hasil}",
                        )
                    )
                    langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
                    return {
                        "berhasil": True,
                        "jenis": "Limit Hingga & Trigonometri",
                        "soal_latex": soal_latex,
                        "hasil_latex": hasil_latex,
                        "hasil_teks": hasil_teks,
                        "langkah": langkah,
                        "error": None,
                    }

        # Fallback: Aturan L'Hôpital
        langkah_lh = _langkah_lhopital(kerja_num, kerja_den, kerja_var, titik_kerja)
        if langkah_lh:
            langkah.extend(langkah_lh)
            sudah_selesai = any(
                s["judul"] == "Substitusi langsung hasil turunan" for s in langkah_lh
            )
            if not sudah_selesai:
                langkah.append(
                    _buat_langkah(
                        "Sederhanakan dan evaluasi simbolik",
                        "Hasil turunan belum langsung memberikan nilai yang terdefinisi, sehingga ekspresi "
                        "perlu disederhanakan lebih lanjut lalu dievaluasi secara simbolik. Dari proses ini "
                        f"diperoleh nilai limit {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
                        rf"{soal_latex} = {hasil_latex}",
                    )
                )
                langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
        else:
            langkah.append(
                _buat_langkah(
                    "Sederhanakan dan evaluasi simbolik",
                    "Tidak ada pola identitas atau ekuivalensi dasar yang cukup untuk mengevaluasi bentuk "
                    "ini, sehingga ekspresi disederhanakan secara aljabar lalu dievaluasi secara simbolik. "
                    f"Hasilnya adalah {hasil_teks}. Langkah terakhir adalah menuliskan kesimpulan.",
                    rf"{soal_latex} = {hasil_latex}",
                )
            )
            langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))
    else:
        if isinstance(hasil_akhir, AccumBounds):
            langkah.append(
                _buat_langkah(
                    "Analisis perilaku fungsi di sekitar titik pendekatan",
                    f"Saat {var} mendekati {titik_teks}, nilai fungsi terus berosilasi tanpa menuju satu "
                    "angka tetap. Karena tidak ada satu nilai yang didekati, limit tidak ada. Langkah "
                    "terakhir adalah menuliskan kesimpulan.",
                    rf"{soal_latex} = {hasil_latex}",
                )
            )
        else:
            langkah.append(
                _buat_langkah(
                    "Evaluasi perilaku limit",
                    f"Substitusi langsung pada {var} = {titik_teks} tidak menghasilkan bentuk terdefinisi "
                    "biasa karena penyebut menuju 0. Pemeriksaan limit kiri dan limit kanan menunjukkan "
                    f"kedua sisi menuju nilai yang sama, sehingga limitnya adalah {hasil_teks}. Langkah "
                    "terakhir adalah menuliskan kesimpulan.",
                    rf"{soal_latex} = {hasil_latex}",
                )
            )
        langkah.append(_langkah_hasil_akhir(soal_latex, hasil_latex, hasil_teks))

    return {
        "berhasil": True,
        "jenis": "Limit Hingga & Trigonometri",
        "soal_latex": soal_latex,
        "hasil_latex": hasil_latex,
        "hasil_teks": hasil_teks,
        "langkah": langkah,
        "error": None,
    }
