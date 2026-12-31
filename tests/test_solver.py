"""Pengujian otomatis untuk solver, parser, validator, dan bank contoh soal.

Cara menjalankan dari folder utama (proyek_kalkulus/):
    python -m unittest discover -s tests -v
atau langsung:
    python tests/test_solver.py
"""

from pathlib import Path
import sys
import unittest

import sympy as sp

# Pastikan folder utama proyek selalu terbaca di sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import (
    parse_ekspresi,
    parse_nilai_pendekatan,
    selesaikan_limit_tak_hingga,
    selesaikan_limit_trigonometri,
    validasi_ekspresi,
    validasi_pendekatan,
    validasi_variabel,
)
from data import (
    CONTOH_LIMIT_TAK_HINGGA,
    CONTOH_LIMIT_TRIGONOMETRI,
    SEMUA_CONTOH_SOAL,
    ambil_contoh_soal,
    cari_contoh_by_id,
)


def _samakan_hasil(hasil_teks: str, target: str) -> bool:
    """Membandingkan teks hasil solver dengan target (teks langsung atau simbolik)."""
    bersih_hasil = hasil_teks.strip()
    bersih_target = target.strip()
    if bersih_hasil == bersih_target:
        return True

    peta_inf = {
        "∞": sp.oo,
        "oo": sp.oo,
        "+oo": sp.oo,
        "-∞": -sp.oo,
        "-oo": -sp.oo,
    }
    if bersih_hasil in peta_inf and bersih_target in peta_inf:
        return peta_inf[bersih_hasil] == peta_inf[bersih_target]

    try:
        selisih = sp.simplify(sp.sympify(bersih_hasil) - sp.sympify(bersih_target))
        return selisih == 0
    except Exception:
        return False


class TestValidator(unittest.TestCase):
    """Pengujian keamanan dan validitas input."""

    def test_variabel_valid_dan_tidak_valid(self) -> None:
        for var in ("x", "y", "t", "n", "u"):
            ok, err = validasi_variabel(var)
            self.assertTrue(ok, f"Variabel '{var}' seharusnya valid (error: {err})")

        for var_salah in ("", "   ", "k", "x1", "sin"):
            ok, err = validasi_variabel(var_salah)
            self.assertFalse(ok, f"Variabel '{var_salah}' seharusnya ditolak")
            self.assertIsNotNone(err)

    def test_ekspresi_berbahaya_dan_rusak_ditolak(self) -> None:
        kasus_ditolak = [
            "",
            "   ",
            "__import__('os').system('ls')",
            "eval('1+1')",
            "(sin(x) + 1",
            "sin()",
            "x @ 2",
        ]
        for teks in kasus_ditolak:
            ok, err = validasi_ekspresi(teks, variabel="x")
            self.assertFalse(ok, f"Input '{teks}' seharusnya ditolak")
            self.assertIsNotNone(err)

    def test_pendekatan_valid_dan_kosong(self) -> None:
        ok_empty, err_empty = validasi_pendekatan("", mode="trigonometri")
        self.assertFalse(ok_empty)
        self.assertIsNotNone(err_empty)

        ok_valid, err_valid = validasi_pendekatan("oo", mode="tak_hingga")
        self.assertTrue(ok_valid, f"Error tidak terduga: {err_valid}")

        ok_terlalu_panjang, err_terlalu_panjang = validasi_pendekatan(
            "0" * 101, mode="trigonometri"
        )
        self.assertFalse(ok_terlalu_panjang)
        self.assertIsNotNone(err_terlalu_panjang)

    def test_koma_argumen_dan_desimal(self) -> None:
        for teks in ("nroot(x, 3)", "sqrt(0,5)"):
            ok, err = validasi_ekspresi(teks, variabel="x")
            self.assertTrue(ok, f"Input '{teks}' seharusnya valid: {err}")

        ok, err = validasi_ekspresi("sin(x, 2)", variabel="x")
        self.assertFalse(ok)
        self.assertIsNotNone(err)

    def test_fungsi_log_eksponen_invers_dan_e_ditolak(self) -> None:
        for teks in (
            "ln(x)",
            "log(x)",
            "log10(x)",
            "log(x, 10)",
            "exp(x)",
            "e^x",
            "e",
            "asin(x)",
            "acos(x)",
            "atan(x)",
            "arcsin(x)",
        ):
            with self.subTest(ekspresi=teks):
                ok, err = validasi_ekspresi(teks, variabel="x")
                self.assertFalse(ok)
                self.assertIsNotNone(err)


class TestParser(unittest.TestCase):
    """Pengujian normalisasi notasi matematika (pangkat, akar, trig, tak hingga)."""

    def test_parse_ekspresi_umum(self) -> None:
        expr, var = parse_ekspresi("sin^2(3x) + sqrt(4x^2 + 1)", variabel="x")
        self.assertEqual(str(var), "x")
        self.assertEqual(
            sp.simplify(expr - (sp.sin(3 * var) ** 2 + sp.sqrt(4 * var**2 + 1))),
            0,
        )

        expr_id, var_id = parse_ekspresi("tg(2x) + akar(x)", variabel="x")
        self.assertEqual(
            sp.simplify(expr_id - (sp.tan(2 * var_id) + sp.sqrt(var_id))),
            0,
        )

    def test_parse_nilai_pendekatan(self) -> None:
        self.assertEqual(parse_nilai_pendekatan("oo", mode="tak_hingga"), sp.oo)
        self.assertEqual(parse_nilai_pendekatan("-∞", mode="tak_hingga"), -sp.oo)
        self.assertEqual(parse_nilai_pendekatan("pi/4", mode="trigonometri"), sp.pi / 4)
        self.assertEqual(parse_nilai_pendekatan("0", mode="trigonometri"), 0)
        self.assertEqual(parse_nilai_pendekatan("takhingga", mode="tak_hingga"), sp.oo)
        self.assertEqual(parse_nilai_pendekatan("tak hingga", mode="tak_hingga"), sp.oo)
        self.assertEqual(parse_nilai_pendekatan("-takhingga", mode="tak_hingga"), -sp.oo)

    def test_akar_real_cbrt_dan_nroot(self) -> None:
        expr_cbrt, var_cbrt = parse_ekspresi("cbrt(x)", variabel="x")
        self.assertEqual(expr_cbrt.subs(var_cbrt, -8), -2)

        expr_nroot, var_nroot = parse_ekspresi("nroot(x, 3)", variabel="x")
        self.assertEqual(expr_nroot.subs(var_nroot, -8), -2)


class TestBankContohSoal(unittest.TestCase):
    """Memastikan seluruh contoh soal di data/contoh_soal.py selesai dengan hasil tepat."""

    def test_jumlah_dan_fungsi_helper_data(self) -> None:
        self.assertGreaterEqual(len(CONTOH_LIMIT_TAK_HINGGA), 8)
        self.assertGreaterEqual(len(CONTOH_LIMIT_TRIGONOMETRI), 8)
        self.assertEqual(
            len(SEMUA_CONTOH_SOAL),
            len(CONTOH_LIMIT_TAK_HINGGA) + len(CONTOH_LIMIT_TRIGONOMETRI),
        )
        self.assertIn("tak_hingga", ambil_contoh_soal("tak_hingga"))
        self.assertIn("trigonometri", ambil_contoh_soal("trigonometri"))
        self.assertIsNotNone(cari_contoh_by_id("inf-1"))
        self.assertIsNotNone(cari_contoh_by_id("trig-1"))
        self.assertIsNone(cari_contoh_by_id("tidak-ada"))

    def test_semua_contoh_limit_tak_hingga(self) -> None:
        for soal in CONTOH_LIMIT_TAK_HINGGA:
            with self.subTest(id=soal["id"], ekspresi=soal["ekspresi"]):
                hasil = selesaikan_limit_tak_hingga(
                    soal["ekspresi"],
                    titik_str=soal["titik"],
                    variabel_str=soal["variabel"],
                )
                self.assertTrue(hasil["berhasil"], f"Gagal pada {soal['id']}: {hasil['error']}")
                self.assertGreater(len(hasil["langkah"]), 0, f"Langkah kosong pada {soal['id']}")
                self.assertTrue(
                    _samakan_hasil(hasil["hasil_teks"], soal["hasil_diharapkan"]),
                    f"{soal['id']}: dapat '{hasil['hasil_teks']}', diharapkan '{soal['hasil_diharapkan']}'",
                )

    def test_semua_contoh_limit_trigonometri(self) -> None:
        for soal in CONTOH_LIMIT_TRIGONOMETRI:
            with self.subTest(id=soal["id"], ekspresi=soal["ekspresi"]):
                hasil = selesaikan_limit_trigonometri(
                    soal["ekspresi"],
                    titik_str=soal["titik"],
                    variabel_str=soal["variabel"],
                )
                self.assertTrue(hasil["berhasil"], f"Gagal pada {soal['id']}: {hasil['error']}")
                self.assertGreater(len(hasil["langkah"]), 0, f"Langkah kosong pada {soal['id']}")
                self.assertTrue(
                    _samakan_hasil(hasil["hasil_teks"], soal["hasil_diharapkan"]),
                    f"{soal['id']}: dapat '{hasil['hasil_teks']}', diharapkan '{soal['hasil_diharapkan']}'",
                )


class TestKasusKhusus(unittest.TestCase):
    """Pengujian kasus tepi: substitusi langsung, osilasi, tidak ada, variabel lain, & error."""

    def test_limit_trigonometri_substitusi_langsung(self) -> None:
        hasil = selesaikan_limit_trigonometri("cos(x)", titik_str="0", variabel_str="x")
        self.assertTrue(hasil["berhasil"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "1"))
        self.assertGreater(len(hasil["langkah"]), 0)

    def test_limit_trigonometri_berosilasi_tak_hingga(self) -> None:
        hasil = selesaikan_limit_trigonometri("sin(x)", titik_str="oo", variabel_str="x")
        self.assertTrue(hasil["berhasil"])
        self.assertIn("berosilasi", hasil["hasil_teks"].lower())

    def test_limit_trigonometri_tidak_ada_kiri_kanan_beda(self) -> None:
        hasil = selesaikan_limit_trigonometri("1/sin(x)", titik_str="0", variabel_str="x")
        self.assertTrue(hasil["berhasil"])
        self.assertEqual(hasil["hasil_teks"], "Tidak ada")

    def test_limit_tak_hingga_variabel_selain_x(self) -> None:
        hasil = selesaikan_limit_tak_hingga("(4t^2 - 1)/(2t^2 + 3)", titik_str="oo", variabel_str="t")
        self.assertTrue(hasil["berhasil"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "2"))

    def test_langkah_limit_tak_hingga_substitusi_dan_hasil_akhir(self) -> None:
        kasus = [
            ("sqrt(x^2 + 4x + 1) - sqrt(x^2 - 2x + 3)", "oo", "3"),
            ("sqrt(x^2 + 4x + 1) - sqrt(x^2 - 2x + 3)", "-oo", "-3"),
            ("sqrt(4x^2 + 6x) - 2x", "oo", "3/2"),
            ("sqrt(4x^2 + 1)/(x - 3)", "-oo", "-2"),
            ("(3x^2 + 2x - 1)/(2x^2 - x + 5)", "oo", "3/2"),
        ]
        for ekspresi, titik, harapan in kasus:
            with self.subTest(ekspresi=ekspresi, titik=titik):
                hasil = selesaikan_limit_tak_hingga(
                    ekspresi, titik_str=titik, variabel_str="x"
                )
                self.assertTrue(hasil["berhasil"], hasil["error"])
                self.assertTrue(_samakan_hasil(hasil["hasil_teks"], harapan))
                judul = [langkah["judul"] for langkah in hasil["langkah"]]
                self.assertEqual(judul[-1], "Hasil akhir")
                self.assertIn("Substitusi nilai tak hingga", judul)
                langkah_akhir = hasil["langkah"][-1]
                self.assertTrue(langkah_akhir["rumus_latex"].startswith(r"\boxed{"))
                self.assertIn(hasil["hasil_latex"], langkah_akhir["rumus_latex"])

        hasil_sekawan = selesaikan_limit_tak_hingga(
            "sqrt(x^2 + 4x + 1) - sqrt(x^2 - 2x + 3)", titik_str="oo", variabel_str="x"
        )
        judul = [langkah["judul"] for langkah in hasil_sekawan["langkah"]]
        self.assertLess(
            judul.index("Sederhanakan hasil perkalian sekawan"),
            judul.index("Substitusi nilai tak hingga"),
        )

    def test_langkah_menggunakan_aturan_dasar_pecahan_dan_akar(self) -> None:
        hasil = selesaikan_limit_tak_hingga(
            "(-x + sqrt(x^2 + 6x))/(-x/(x+2) + (2x+1)/(x+1))",
            titik_str="oo",
            variabel_str="x",
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "3"))
        judul = [langkah["judul"] for langkah in hasil["langkah"]]
        self.assertIn("Samakan penyebut pada bagian penyebut", judul)
        self.assertIn("Kalikan dengan bentuk sekawan", judul)
        self.assertIn("Sederhanakan hasil perkalian sekawan", judul)
        self.assertLess(
            judul.index("Samakan penyebut pada bagian penyebut"),
            judul.index("Kalikan dengan bentuk sekawan"),
        )
        self.assertLess(
            judul.index("Kalikan dengan bentuk sekawan"),
            judul.index("Substitusi nilai tak hingga"),
        )
        for langkah in hasil["langkah"]:
            self.assertNotIn("\\", langkah["penjelasan"])

    def test_langkah_pecahan_menyamakan_penyebut_terlebih_dahulu(self) -> None:
        hasil = selesaikan_limit_tak_hingga(
            "1/x + 2/(x+1)", titik_str="oo", variabel_str="x"
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "0"))
        self.assertEqual(hasil["langkah"][0]["judul"], "Samakan penyebut pecahan")

    def test_langkah_dua_selisih_akar_pembilang_dan_penyebut(self) -> None:
        hasil = selesaikan_limit_tak_hingga(
            "(sqrt(4x^2+3x-2)-sqrt(4x^2-5x+1))/(sqrt(9x^2+x)-3x)",
            titik_str="oo",
            variabel_str="x",
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "12"))
        judul = [langkah["judul"] for langkah in hasil["langkah"]]
        self.assertIn("Kalikan pembilang dengan bentuk sekawan", judul)
        self.assertIn("Kalikan penyebut dengan bentuk sekawan", judul)
        self.assertLess(
            judul.index("Kalikan pembilang dengan bentuk sekawan"),
            judul.index("Kalikan penyebut dengan bentuk sekawan"),
        )
        self.assertIn("Substitusi nilai tak hingga", judul)

    def test_langkah_produk_akar_trig_ringkas(self) -> None:
        hasil = selesaikan_limit_tak_hingga(
            "(sqrt(x^2+6*x*cos(1/x)+5)+x)*(sin(4/x)/(2/x))",
            titik_str="-oo",
            variabel_str="x",
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "-6"))
        judul = [langkah["judul"] for langkah in hasil["langkah"]]
        self.assertIn("Pisahkan menjadi dua bagian", judul)
        self.assertIn("Substitusi x = -t", judul)
        self.assertIn("Kalikan dengan bentuk sekawan", judul)
        self.assertIn("Bagi pembilang dan penyebut dengan t", judul)
        self.assertIn("Substitusi u = 1/x", judul)
        self.assertIn("Gunakan limit trigonometri dasar", judul)
        self.assertTrue(all(judul.count(j) == 1 for j in set(judul)))
        self.assertEqual(judul[-1], "Hasil akhir")
        for langkah in hasil["langkah"]:
            self.assertNotIn("\\", langkah["penjelasan"])
            self.assertNotIn("Langkah berikutnya", langkah["penjelasan"])
            self.assertLessEqual(len(langkah["penjelasan"]), 220)
        rumus = " ".join(langkah["rumus_latex"] for langkah in hasil["langkah"])
        self.assertIn(r"-6", rumus)
        self.assertIn(r"= -3", rumus)
        self.assertIn(r"= 2", rumus)

    def test_langkah_limit_tak_hingga_trigonometri_terbatas(self) -> None:
        kasus = [
            ("sin(x)/x", "0"),
            ("(2x + sin(x))/x", "2"),
            ("(3x + sin(2x))/(x + cos(x))", "3"),
            ("(sin(x) + cos(x))/x", "0"),
        ]
        for ekspresi, harapan in kasus:
            with self.subTest(ekspresi=ekspresi):
                hasil = selesaikan_limit_tak_hingga(
                    ekspresi, titik_str="oo", variabel_str="x"
                )
                self.assertTrue(hasil["berhasil"], hasil["error"])
                self.assertTrue(_samakan_hasil(hasil["hasil_teks"], harapan))
                judul = [langkah["judul"] for langkah in hasil["langkah"]]
                self.assertGreaterEqual(len(judul), 5)
                self.assertIn("Identifikasi suku dominan dan suku trigonometri terbatas", judul)
                self.assertIn("Bagi pembilang dan penyebut dengan x", judul)
                self.assertIn("Terapkan Teorema Apit pada suku trigonometri", judul)
                self.assertIn("Substitusi nilai tak hingga", judul)
                self.assertEqual(judul[-1], "Hasil akhir")
                for langkah in hasil["langkah"]:
                    self.assertNotIn("\\", langkah["penjelasan"])

                langkah_apit = next(
                    langkah
                    for langkah in hasil["langkah"]
                    if langkah["judul"] == "Terapkan Teorema Apit pada suku trigonometri"
                )
                self.assertIn(r"\longrightarrow 0", langkah_apit["rumus_latex"])
                if "cos(x)" in ekspresi and "sin(2x)" not in ekspresi:
                    self.assertIn(r"\frac{2}{\left|{x}\right|}", langkah_apit["rumus_latex"])

    def test_langkah_trig_tak_hingga_substitusi_resiprokal(self) -> None:
        kasus = [
            ("x*sin(1/x)", "1"),
            ("sin(1/x)", "0"),
            ("x^2*(1 - cos(1/x))", "1/2"),
        ]
        for ekspresi, harapan in kasus:
            with self.subTest(ekspresi=ekspresi):
                hasil = selesaikan_limit_tak_hingga(
                    ekspresi, titik_str="oo", variabel_str="x"
                )
                self.assertTrue(hasil["berhasil"], hasil["error"])
                self.assertTrue(_samakan_hasil(hasil["hasil_teks"], harapan))
                judul = [langkah["judul"] for langkah in hasil["langkah"]]
                self.assertEqual(judul[0], "Substitusi balik u = 1/x")
                self.assertGreaterEqual(len(judul), 3)
                self.assertEqual(judul[-1], "Hasil akhir")
                for langkah in hasil["langkah"]:
                    self.assertNotIn("\\", langkah["penjelasan"])

    def test_langkah_trig_tak_hingga_osilasi(self) -> None:
        hasil_cos = selesaikan_limit_tak_hingga("cos(x)", titik_str="oo", variabel_str="x")
        self.assertTrue(hasil_cos["berhasil"], hasil_cos["error"])
        self.assertIn("berosilasi", hasil_cos["hasil_teks"].lower())
        judul = [langkah["judul"] for langkah in hasil_cos["langkah"]]
        self.assertEqual(judul[0], "Analisis osilasi fungsi trigonometri")
        self.assertIn("Bandingkan nilai pada dua barisan menuju tak hingga", judul)
        self.assertIn("Simpulkan limit tidak ada", judul)
        self.assertEqual(judul[-1], "Hasil akhir")
        self.assertGreaterEqual(len(judul), 4)
        langkah_barisan = next(
            langkah
            for langkah in hasil_cos["langkah"]
            if langkah["judul"] == "Bandingkan nilai pada dua barisan menuju tak hingga"
        )
        self.assertIn(r"f(x_n) \to 1", langkah_barisan["rumus_latex"])
        self.assertIn(r"f(y_n) \to 0", langkah_barisan["rumus_latex"])

        hasil_unbounded = selesaikan_limit_tak_hingga(
            "x*cos(x)", titik_str="oo", variabel_str="x"
        )
        self.assertTrue(hasil_unbounded["berhasil"], hasil_unbounded["error"])
        self.assertEqual(hasil_unbounded["hasil_teks"], "Tidak ada (berosilasi tanpa batas)")
        self.assertNotIn("Piecewise", hasil_unbounded["hasil_latex"])
        self.assertNotIn("nan", hasil_unbounded["hasil_latex"].lower())
        judul_unbounded = [langkah["judul"] for langkah in hasil_unbounded["langkah"]]
        self.assertIn("Bandingkan nilai pada dua barisan menuju tak hingga", judul_unbounded)
        self.assertGreaterEqual(len(judul_unbounded), 4)
        for langkah in hasil_unbounded["langkah"]:
            self.assertNotIn("\\", langkah["penjelasan"])

    def test_langkah_limit_hingga_akar_menggunakan_sekawan(self) -> None:
        hasil = selesaikan_limit_trigonometri(
            "(sqrt(x+1)-1)/x", titik_str="0", variabel_str="x"
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "1/2"))
        judul = [langkah["judul"] for langkah in hasil["langkah"]]
        self.assertIn("Kalikan dengan bentuk sekawan", judul)
        self.assertIn("Sederhanakan hasil perkalian sekawan", judul)
        self.assertLess(
            judul.index("Uji substitusi langsung"),
            judul.index("Kalikan dengan bentuk sekawan"),
        )
        for langkah in hasil["langkah"]:
            self.assertNotIn("\\", langkah["penjelasan"])

    def test_input_tidak_valid_mengembalikan_berhasil_false(self) -> None:
        hasil_trig = selesaikan_limit_trigonometri("eval(x)", titik_str="0", variabel_str="x")
        self.assertFalse(hasil_trig["berhasil"])
        self.assertIsNotNone(hasil_trig["error"])

        hasil_inf = selesaikan_limit_tak_hingga("(sin(x)", titik_str="oo", variabel_str="x")
        self.assertFalse(hasil_inf["berhasil"])
        self.assertIsNotNone(hasil_inf["error"])

    def test_hasil_kompleks_ditolak(self) -> None:
        kasus = [
            ("sqrt(x)", "-1", selesaikan_limit_trigonometri),
            ("x^(1/3)", "-8", selesaikan_limit_trigonometri),
            ("sqrt(x^2 - 4)", "0", selesaikan_limit_trigonometri),
        ]
        for ekspresi, titik, solver in kasus:
            with self.subTest(ekspresi=ekspresi, titik=titik):
                hasil = solver(ekspresi, titik_str=titik, variabel_str="x")
                self.assertFalse(hasil["berhasil"])
                self.assertIn("bilangan real", hasil["error"])

    def test_akar_real_cbrt_dan_nroot(self) -> None:
        hasil_cbrt = selesaikan_limit_trigonometri("cbrt(x)", titik_str="-8", variabel_str="x")
        self.assertTrue(hasil_cbrt["berhasil"])
        self.assertTrue(_samakan_hasil(hasil_cbrt["hasil_teks"], "-2"))

        hasil_nroot = selesaikan_limit_trigonometri("nroot(x, 3)", titik_str="-8", variabel_str="x")
        self.assertTrue(hasil_nroot["berhasil"])
        self.assertTrue(_samakan_hasil(hasil_nroot["hasil_teks"], "-2"))

        hasil_nroot_genap = selesaikan_limit_trigonometri(
            "nroot(x, 2)", titik_str="-4", variabel_str="x"
        )
        self.assertFalse(hasil_nroot_genap["berhasil"])

        for teks in ("log(x, 10)", "log10(x)", "ln(x)", "exp(x)", "asin(x)", "e^x"):
            with self.subTest(ekspresi=teks):
                hasil = selesaikan_limit_trigonometri(
                    teks, titik_str="0", variabel_str="x"
                )
                self.assertFalse(hasil["berhasil"])
                self.assertIsNotNone(hasil["error"])

    def test_lhopital_konvergen_lebih_dari_tiga_langkah(self) -> None:
        hasil = selesaikan_limit_trigonometri(
            "(1 - cos(x^2))/x^4", titik_str="0", variabel_str="x"
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertTrue(_samakan_hasil(hasil["hasil_teks"], "1/2"))
        self.assertGreaterEqual(len(hasil["langkah"]), 4)
        self.assertEqual(hasil["langkah"][-1]["judul"], "Substitusi langsung hasil turunan")


if __name__ == "__main__":
    unittest.main(verbosity=2)
