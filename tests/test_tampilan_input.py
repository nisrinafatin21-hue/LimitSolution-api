"""Pengujian tampilan Input interpretation agar mengikuti bentuk input pengguna."""

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.limit_tak_hingga import selesaikan_limit_tak_hingga  # noqa: E402
from core.tampilan_input import buat_soal_latex_asli  # noqa: E402


INPUT_MATH_IMPLISIT = (
    "((sqrt(4x^(2)+3x-2)-sqrt(4x^(2)-5x+1))"
    "/(sqrt(9x^(2)+x)-3x))"
)

INPUT_MATH_EKSPLISIT = (
    "((sqrt(((4x)^(2))+3x-2)-sqrt(((4x)^(2))-5x+1))"
    "/(sqrt(((9x)^(2))+x)-3x))"
)


class TestTampilanInput(unittest.TestCase):
    def test_input_math_pangkat_koefisien_variabel(self) -> None:
        latex = buat_soal_latex_asli(INPUT_MATH_IMPLISIT, "x", r"\infty")
        self.assertIsNotNone(latex)
        self.assertIn(r"\sqrt{4 x^{2} + 3 x - 2}", latex)
        self.assertIn(r"\sqrt{9 x^{2} + x}", latex)
        self.assertNotIn(r"\left(4 x\right)^{2}", latex)
        self.assertNotIn("16", latex)
        self.assertNotIn("81", latex)
        self.assertLess(latex.index("3 x - 2"), latex.index("5 x + 1"))
        self.assertLess(latex.index("4 x"), latex.index("9 x"))

    def test_kurung_eksplisit_tetap_mengelompokkan_basis(self) -> None:
        latex = buat_soal_latex_asli(INPUT_MATH_EKSPLISIT, "x", r"\infty")
        self.assertIsNotNone(latex)
        self.assertIn(r"\sqrt{\left(4 x\right)^{2} + 3 x - 2}", latex)
        self.assertIn(r"\sqrt{\left(9 x\right)^{2} + x}", latex)

    def test_urutan_pecahan_dipertahankan(self) -> None:
        latex = buat_soal_latex_asli("1/x + 2/(x+1)", "x", r"\infty")
        self.assertEqual(
            latex,
            r"\lim_{x \to \infty} \frac{1}{x} + \frac{2}{x + 1}",
        )

    def test_bentuk_trigonometri_dipertahankan(self) -> None:
        latex = buat_soal_latex_asli("(1 - cos(4x))/x^2", "x", "0")
        self.assertIsNotNone(latex)
        self.assertIn(r"1 - \cos\left(4 x\right)", latex)
        self.assertIn(r"x^{2}", latex)
        self.assertNotIn(r"1 - \cos^{2}", latex)

    def test_solver_memakai_bentuk_input_asli(self) -> None:
        hasil = selesaikan_limit_tak_hingga(
            INPUT_MATH_IMPLISIT, titik_str="oo", variabel_str="x"
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertEqual(hasil["hasil_teks"], "12")
        self.assertIn(r"4 x^{2}", hasil["soal_latex"])
        self.assertIn(r"9 x^{2}", hasil["soal_latex"])
        self.assertNotIn(r"\left(4 x\right)^{2}", hasil["soal_latex"])
        self.assertIn(r"4 x^{2}", hasil["langkah"][-1]["rumus_latex"])

    def test_solver_menghormati_kurung_eksplisit(self) -> None:
        hasil = selesaikan_limit_tak_hingga(
            INPUT_MATH_EKSPLISIT, titik_str="oo", variabel_str="x"
        )
        self.assertTrue(hasil["berhasil"], hasil["error"])
        self.assertEqual(hasil["hasil_teks"], "0")
        self.assertIn(r"\left(4 x\right)^{2}", hasil["soal_latex"])
        self.assertIn(r"\left(9 x\right)^{2}", hasil["soal_latex"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
