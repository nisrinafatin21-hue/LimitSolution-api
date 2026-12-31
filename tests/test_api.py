"""Pengujian kontrak API /api/solve."""

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app  # noqa: E402


class TestApiSolve(unittest.TestCase):
    def setUp(self) -> None:
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_nilai_null_tidak_menjadi_string_none(self) -> None:
        resp = self.client.post(
            "/api/solve",
            json={"jenis": "trigonometri", "ekspresi": None, "titik": "0"},
        )
        data = resp.get_json()
        self.assertEqual(resp.status_code, 400)
        self.assertFalse(data["berhasil"])
        self.assertNotIn("none", data["error"].lower())

    def test_titik_terlalu_panjang_ditolak(self) -> None:
        resp = self.client.post(
            "/api/solve",
            json={
                "jenis": "trigonometri",
                "ekspresi": "sin(x)/x",
                "titik": "0" * 101,
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("terlalu panjang", resp.get_json()["error"])

    def test_nroot_dan_hasil_kompleks_lewat_api(self) -> None:
        resp_nroot = self.client.post(
            "/api/solve",
            json={"jenis": "trigonometri", "ekspresi": "nroot(x, 3)", "titik": "-8"},
        )
        data_nroot = resp_nroot.get_json()
        self.assertEqual(resp_nroot.status_code, 200)
        self.assertTrue(data_nroot["berhasil"])
        self.assertEqual(data_nroot["hasil_teks"], "-2")

        resp_kompleks = self.client.post(
            "/api/solve",
            json={"jenis": "trigonometri", "ekspresi": "sqrt(x)", "titik": "-1"},
        )
        self.assertEqual(resp_kompleks.status_code, 400)
        self.assertFalse(resp_kompleks.get_json()["berhasil"])

        resp_log = self.client.post(
            "/api/solve",
            json={"jenis": "trigonometri", "ekspresi": "log(x, 10)", "titik": "100"},
        )
        self.assertEqual(resp_log.status_code, 400)
        self.assertFalse(resp_log.get_json()["berhasil"])

    def test_soal_latex_mempertahankan_bentuk_input_math(self) -> None:
        resp = self.client.post(
            "/api/solve",
            json={
                "jenis": "tak_hingga",
                "ekspresi": (
                    "((sqrt(4x^(2)+3x-2)-sqrt(4x^(2)-5x+1))"
                    "/(sqrt(9x^(2)+x)-3x))"
                ),
                "titik": "oo",
                "variabel": "x",
            },
        )
        data = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["berhasil"])
        self.assertEqual(data["hasil_teks"], "12")
        self.assertIn(r"4 x^{2}", data["soal_latex"])
        self.assertIn(r"9 x^{2}", data["soal_latex"])
        self.assertNotIn(r"\left(4 x\right)^{2}", data["soal_latex"])
        self.assertIn(r"4 x^{2}", data["langkah"][-1]["rumus_latex"])
        self.assertIn("= 12", data["langkah"][-1]["rumus_latex"])

    def test_kurung_eksplisit_pada_input_math_tetap_dihormati(self) -> None:
        resp = self.client.post(
            "/api/solve",
            json={
                "jenis": "tak_hingga",
                "ekspresi": (
                    "((sqrt(((4x)^(2))+3x-2)-sqrt(((4x)^(2))-5x+1))"
                    "/(sqrt(((9x)^(2))+x)-3x))"
                ),
                "titik": "oo",
                "variabel": "x",
            },
        )
        data = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["berhasil"])
        self.assertEqual(data["hasil_teks"], "0")
        self.assertIn(r"\left(4 x\right)^{2}", data["soal_latex"])
        self.assertIn(r"\left(9 x\right)^{2}", data["soal_latex"])

    def test_frasa_limit_bahasa_inggris_dipahami(self) -> None:
        resp = self.client.post(
            "/api/solve",
            json={
                "ekspresi": (
                    "limit as x approaches infinity of "
                    "(sqrt(4x^2 + 3x - 2) - sqrt(4x^2 - 5x + 1)) / "
                    "(sqrt(9x^2 + x) - 3x)"
                ),
            },
        )
        data = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["berhasil"])
        self.assertEqual(data["hasil_teks"], "12")

    def test_frasa_limit_of_expr_as_var_approaches(self) -> None:
        resp = self.client.post(
            "/api/solve",
            json={
                "ekspresi": "limit of sin(t)/t as t approaches 0",
                "jenis": "tak_hingga",
            },
        )
        data = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["berhasil"])
        self.assertEqual(data["hasil_teks"], "1")

    def test_permintaan_terlalu_besar_ditolak(self) -> None:
        resp = self.client.post(
            "/api/solve",
            data="x" * (40 * 1024),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 413)
        self.assertFalse(resp.get_json()["berhasil"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
