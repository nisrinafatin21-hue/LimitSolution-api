"""Penguraian input batas bergaya bahasa natural (Natural Language) yang sederhana."""

import re
from typing import Dict, Optional

_POLA_AS_VAR_OF = re.compile(
    r"^\s*(?:limit|lim)\s+as\s+([a-zA-Z])\s+"
    r"(?:approaches(?:\s+to)?|goes\s+to|tends\s+to|tends?\s+toward(?:s)?)\s+"
    r"(.+?)\s+of\s+(.+?)\s*$",
    re.IGNORECASE,
)

_POLA_OF_EXPR_AS_VAR = re.compile(
    r"^\s*(?:limit|lim)\s+(?:of\s+)?(.+?)\s+as\s+([a-zA-Z])\s+"
    r"(?:approaches(?:\s+to)?|goes\s+to|tends\s+to|tends?\s+toward(?:s)?)\s+"
    r"(.+?)\s*$",
    re.IGNORECASE,
)

_POLA_EXPR_AS_VAR_ARROW = re.compile(
    r"^\s*(?:limit|lim)\s+(.+?)\s+as\s+([a-zA-Z])\s*"
    r"(?:->|→|approaches(?:\s+to)?|goes\s+to|tends\s+to)\s*(.+?)\s*$",
    re.IGNORECASE,
)

_TOKEN_TAK_HINGGA = {
    "oo",
    "+oo",
    "-oo",
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
    "takhingga",
    "+takhingga",
    "-takhingga",
}


def normalisasi_titik_natural(teks: str) -> str:
    """Mengubah ungkapan titik seperti 'negative infinity' menjadi token numerik/tak hingga."""
    nilai = " ".join((teks or "").strip().lower().split())
    khusus = {
        "infinity": "oo",
        "positive infinity": "oo",
        "plus infinity": "oo",
        "negative infinity": "-oo",
        "minus infinity": "-oo",
        "tak hingga": "oo",
        "positif tak hingga": "oo",
        "negatif tak hingga": "-oo",
        "minus tak hingga": "-oo",
        "positive oo": "oo",
        "negative oo": "-oo",
        "plus oo": "oo",
        "minus oo": "-oo",
    }
    if nilai in khusus:
        nilai = khusus[nilai]
    else:
        nilai = re.sub(r"\binfinity\b", "oo", nilai)
        nilai = re.sub(r"\b(?:positive|plus)\s+oo\b", "oo", nilai)
        nilai = re.sub(r"\b(?:negative|minus)\s+oo\b", "-oo", nilai)
        nilai = nilai.replace("−", "-").replace("–", "-").replace("∞", "oo")
        nilai = re.sub(r"^-\s+oo$", "-oo", nilai)
        nilai = re.sub(r"\s+", "", nilai)
    return nilai


def uraikan_input_natural(teks: str) -> Optional[Dict[str, str]]:
    """Menguraikan kalimat seperti 'limit as x approaches infinity of ...'.

    Mengembalikan dict berisi ekspresi, variabel, dan titik, atau None jika
    teks bukan kalimat limit bahasa natural yang dikenali.
    """
    if not isinstance(teks, str):
        return None
    kalimat = teks.strip()
    if not kalimat:
        return None

    cocok = _POLA_AS_VAR_OF.match(kalimat)
    if cocok:
        return {
            "ekspresi": cocok.group(3).strip(),
            "variabel": cocok.group(1).lower(),
            "titik": normalisasi_titik_natural(cocok.group(2)),
        }

    cocok = _POLA_OF_EXPR_AS_VAR.match(kalimat)
    if cocok:
        return {
            "ekspresi": cocok.group(1).strip(),
            "variabel": cocok.group(2).lower(),
            "titik": normalisasi_titik_natural(cocok.group(3)),
        }

    cocok = _POLA_EXPR_AS_VAR_ARROW.match(kalimat)
    if cocok:
        return {
            "ekspresi": cocok.group(1).strip(),
            "variabel": cocok.group(2).lower(),
            "titik": normalisasi_titik_natural(cocok.group(3)),
        }

    return None


def adalah_titik_tak_hingga(titik: str) -> bool:
    token = normalisasi_titik_natural(titik)
    return token in _TOKEN_TAK_HINGGA or token in {"oo", "+oo", "-oo"}
