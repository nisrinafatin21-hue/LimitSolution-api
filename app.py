"""Aplikasi web Flask untuk Kalkulator Limit Kalkulus (Langkah demi Langkah).

Jalankan dari folder utama proyek (proyek_kalkulus/):
    python app.py
"""

from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request

from core import (
    selesaikan_limit_tak_hingga,
    selesaikan_limit_trigonometri,
    validasi_variabel,
)
from core.input_natural import adalah_titik_tak_hingga, uraikan_input_natural
from data import (
    CONTOH_LIMIT_TAK_HINGGA,
    CONTOH_LIMIT_TRIGONOMETRI,
    ambil_contoh_soal,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024

# Urutan variabel di dropdown, difilter otomatis sesuai aturan core.validator
_KANDIDAT_VARIABEL = ("x", "y", "z", "t", "n", "u", "h", "a")
VARIABEL_LIST: List[str] = [
    v for v in _KANDIDAT_VARIABEL if validasi_variabel(v)[0]
] or ["x"]


@app.route("/", methods=["GET"])
def index():
    """Menampilkan halaman utama kalkulator limit."""
    return render_template(
        "index.html",
        variabel_list=VARIABEL_LIST,
        contoh_tak_hingga=CONTOH_LIMIT_TAK_HINGGA,
        contoh_trigonometri=CONTOH_LIMIT_TRIGONOMETRI,
    )


def _teks_payload(payload: Dict[str, Any], kunci: str, default: str = "") -> str:
    """Mengambil nilai string dari payload JSON tanpa mengubah null menjadi 'None'."""
    nilai = payload.get(kunci, default)
    if nilai is None:
        return default
    return str(nilai).strip()


@app.errorhandler(413)
def permintaan_terlalu_besar(_error):
    return (
        jsonify(
            {
                "berhasil": False,
                "error": "Ukuran permintaan terlalu besar.",
            }
        ),
        413,
    )


@app.route("/api/contoh", methods=["GET"])
def api_contoh():
    """Mengembalikan daftar contoh soal dalam format JSON."""
    jenis = request.args.get("jenis", "").strip().lower() or None
    return jsonify(ambil_contoh_soal(jenis))


@app.route("/api/solve", methods=["POST"])
def api_solve():
    """Menyelesaikan soal limit berdasarkan input JSON dari frontend."""
    raw_payload = request.get_json(silent=True)
    payload: Dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}

    jenis = (_teks_payload(payload, "jenis", "tak_hingga") or "tak_hingga").lower()
    ekspresi = _teks_payload(payload, "ekspresi", "")
    variabel = _teks_payload(payload, "variabel", "x") or "x"

    natural = uraikan_input_natural(ekspresi)
    if natural is not None:
        ekspresi = natural["ekspresi"]
        variabel = natural["variabel"] or variabel
        titik = natural["titik"]
        jenis = "tak_hingga" if adalah_titik_tak_hingga(titik) else "trigonometri"
    else:
        default_titik = "oo" if jenis == "tak_hingga" else "0"
        titik = _teks_payload(payload, "titik", default_titik)

    if not ekspresi:
        return (
            jsonify(
                {
                    "berhasil": False,
                    "error": "Ekspresi fungsi belum diisi.",
                }
            ),
            400,
        )

    if not titik:
        return (
            jsonify(
                {
                    "berhasil": False,
                    "error": "Nilai pendekatan limit belum diisi.",
                }
            ),
            400,
        )

    if jenis not in ("tak_hingga", "trigonometri"):
        return (
            jsonify(
                {
                    "berhasil": False,
                    "error": f"Jenis limit '{jenis}' tidak dikenali.",
                }
            ),
            400,
        )

    try:
        if jenis == "tak_hingga":
            hasil = selesaikan_limit_tak_hingga(
                ekspresi,
                titik_str=titik,
                variabel_str=variabel,
            )
        else:
            hasil = selesaikan_limit_trigonometri(
                ekspresi,
                titik_str=titik,
                variabel_str=variabel,
            )
    except Exception:
        app.logger.exception("Kesalahan tak terduga saat menyelesaikan limit")
        return (
            jsonify(
                {
                    "berhasil": False,
                    "error": "Terjadi kesalahan internal saat menghitung limit.",
                }
            ),
            500,
        )

    status_code = 200 if hasil.get("berhasil") else 400
    return jsonify(hasil), status_code


if __name__ == "__main__":
    import os

    debug_aktif = os.environ.get("FLASK_DEBUG", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    app.run(debug=debug_aktif, host="127.0.0.1", port=5000)
