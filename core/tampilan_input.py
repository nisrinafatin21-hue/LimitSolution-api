"""Menyusun tampilan LaTeX dari teks input tanpa mengubah urutan atau bentuk aljabar."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

_NAMA_DIKENAL = sorted(
    [
        "sqrt",
        "cbrt",
        "nroot",
        "abs",
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "pi",
        "oo",
    ],
    key=len,
    reverse=True,
)

_FUNGSI_TRIG = {"sin", "cos", "tan", "cot", "sec", "csc"}

_PERINTAH_TRIG = {
    "sin": r"\sin",
    "cos": r"\cos",
    "tan": r"\tan",
    "cot": r"\cot",
    "sec": r"\sec",
    "csc": r"\csc",
}

_SUPERSKRIP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


@dataclass
class _Num:
    value: str


@dataclass
class _Ident:
    name: str


@dataclass
class _Unary:
    op: str
    operand: "_Node"


@dataclass
class _Bin:
    op: str
    left: "_Node"
    right: "_Node"


@dataclass
class _Call:
    name: str
    args: List["_Node"]


_Node = Union[_Num, _Ident, _Unary, _Bin, _Call]


class _GagalTampilan(Exception):
    pass


def _normalisasi_tampilan(teks: str) -> str:
    hasil = teks.strip()
    hasil = (
        hasil.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("·", "*")
        .replace("÷", "/")
        .replace("∞", "oo")
        .replace("π", "pi")
    )
    hasil = re.sub(r"√\s*\(", "sqrt(", hasil)
    hasil = re.sub(r"√\s*([A-Za-z0-9]+)", r"sqrt(\1)", hasil)

    def _ganti_superskrip(cocok: re.Match[str]) -> str:
        digit = cocok.group(0).translate(_SUPERSKRIP_MAP)
        return f"^({digit})"

    hasil = re.sub(r"[⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", _ganti_superskrip, hasil)
    return hasil


def _tokenisasi(teks: str) -> List[Tuple[str, str]]:
    token: List[Tuple[str, str]] = []
    i = 0
    n = len(teks)

    while i < n:
        karakter = teks[i]
        if karakter.isspace():
            i += 1
            continue

        if karakter.isdigit() or (
            karakter == "." and i + 1 < n and teks[i + 1].isdigit()
        ):
            cocok = re.match(r"\d+(?:[.,]\d+)?|\.\d+", teks[i:])
            if not cocok:
                raise _GagalTampilan()
            token.append(("NUMBER", cocok.group(0)))
            i += len(cocok.group(0))
            continue

        if karakter.isalpha():
            sisa = teks[i:].lower()
            nama = next((item for item in _NAMA_DIKENAL if sisa.startswith(item)), None)
            if nama:
                token.append(("IDENT", teks[i : i + len(nama)]))
                i += len(nama)
            else:
                token.append(("IDENT", karakter))
                i += 1
            continue

        if karakter in "+-*/^(),":
            token.append((karakter, karakter))
            i += 1
            continue

        raise _GagalTampilan()

    return token


class _Parser:
    def __init__(self, tokens: Sequence[Tuple[str, str]]) -> None:
        self.tokens = list(tokens)
        self.pos = 0

    def _peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _ambil(self) -> Tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise _GagalTampilan()
        self.pos += 1
        return tok

    def _harapkan(self, jenis: str) -> None:
        tok = self._ambil()
        if tok[0] != jenis:
            raise _GagalTampilan()

    def _bisa_mulai_primary(self) -> bool:
        tok = self._peek()
        return tok is not None and tok[0] in {"NUMBER", "IDENT", "("}

    def parse(self) -> _Node:
        if not self.tokens:
            raise _GagalTampilan()
        node = self._parse_add()
        if self.pos != len(self.tokens):
            raise _GagalTampilan()
        return node

    def _parse_add(self) -> _Node:
        node = self._parse_mul()
        while True:
            tok = self._peek()
            if tok is None or tok[0] not in {"+", "-"}:
                break
            op = self._ambil()[0]
            node = _Bin(op, node, self._parse_mul())
        return node

    def _parse_mul(self) -> _Node:
        node = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is None:
                break
            if tok[0] in {"*", "/"}:
                op = self._ambil()[0]
                node = _Bin(op, node, self._parse_unary())
                continue
            if self._bisa_mulai_primary():
                node = _Bin("imp", node, self._parse_unary())
                continue
            break
        return node

    def _parse_unary(self) -> _Node:
        tok = self._peek()
        if tok is not None and tok[0] in {"+", "-"}:
            op = self._ambil()[0]
            return _Unary(op, self._parse_unary())
        return self._parse_power()

    def _parse_power(self) -> _Node:
        node = self._parse_primary()
        tok = self._peek()
        if tok is not None and tok[0] == "^":
            self._ambil()
            node = _Bin("^", node, self._parse_unary())
        return node

    def _parse_daftar_argumen(self, nama: str) -> _Call:
        self._harapkan("(")
        args: List[_Node] = []
        if self._peek() is not None and self._peek()[0] != ")":
            args.append(self._parse_add())
            while self._peek() is not None and self._peek()[0] == ",":
                self._ambil()
                args.append(self._parse_add())
        self._harapkan(")")
        return _Call(nama.lower(), args)

    def _parse_primary(self) -> _Node:
        tok = self._ambil()
        if tok[0] == "NUMBER":
            return _Num(tok[1])
        if tok[0] == "(":
            node = self._parse_add()
            self._harapkan(")")
            return node
        if tok[0] != "IDENT":
            raise _GagalTampilan()

        nama = tok[1]
        nama_kecil = nama.lower()

        if nama_kecil in _FUNGSI_TRIG:
            simpan = self.pos
            tok_berikut = self._peek()
            if tok_berikut is not None and tok_berikut[0] == "^":
                try:
                    self._ambil()
                    pangkat = self._parse_unary()
                    tok_setelah_pangkat = self._peek()
                    if tok_setelah_pangkat is not None and tok_setelah_pangkat[0] == "(":
                        panggilan = self._parse_daftar_argumen(nama_kecil)
                        return _Bin("^", panggilan, pangkat)
                except _GagalTampilan:
                    pass
                self.pos = simpan

        tok_berikut = self._peek()
        if nama_kecil in {"sqrt", "cbrt", "nroot", "abs", *_FUNGSI_TRIG}:
            if tok_berikut is not None and tok_berikut[0] == "(":
                return self._parse_daftar_argumen(nama_kecil)

        return _Ident(nama)


def _bungkus(teks: str) -> str:
    return rf"\left({teks}\right)"


def _render_anak_tambah(anak: _Node, induk_op: str, sisi: str) -> str:
    teks = _render(anak)
    if isinstance(anak, _Bin) and anak.op in {"+", "-"}:
        if induk_op == "-" and sisi == "kanan":
            return _bungkus(teks)
        return teks
    if isinstance(anak, _Unary) and induk_op == "+" and sisi == "kanan":
        return _bungkus(teks)
    return teks


def _render_anak_kali(anak: _Node, induk_op: str, sisi: str) -> str:
    teks = _render(anak)
    if isinstance(anak, _Bin) and anak.op in {"+", "-"}:
        return _bungkus(teks)
    if isinstance(anak, _Unary) and sisi == "kanan":
        return _bungkus(teks)
    return teks


def _render_tambah(node: _Bin) -> str:
    kiri = _render_anak_tambah(node.left, node.op, "kiri")
    kanan = _render_anak_tambah(node.right, node.op, "kanan")
    return f"{kiri} {node.op} {kanan}"


def _render_kali(node: _Bin) -> str:
    kiri = _render_anak_kali(node.left, node.op, "kiri")
    kanan = _render_anak_kali(node.right, node.op, "kanan")
    pemisah = r" \cdot " if node.op == "*" else " "
    return f"{kiri}{pemisah}{kanan}"


def _render_pangkat(node: _Bin) -> str:
    basis = node.left
    pangkat = _render(node.right)

    if isinstance(basis, _Call) and basis.name in _FUNGSI_TRIG and len(basis.args) == 1:
        perintah = _PERINTAH_TRIG[basis.name]
        argumen = _render(basis.args[0])
        return rf"{perintah}^{{{pangkat}}}{_bungkus(argumen)}"

    teks_basis = _render(basis)
    if not isinstance(basis, (_Num, _Ident)):
        teks_basis = _bungkus(teks_basis)
    return rf"{teks_basis}^{{{pangkat}}}"


def _render_panggilan(node: _Call) -> str:
    nama = node.name.lower()
    args = node.args

    if nama == "sqrt" and len(args) >= 1:
        return rf"\sqrt{{{_render(args[0])}}}"
    if nama == "cbrt" and len(args) >= 1:
        return rf"\sqrt[3]{{{_render(args[0])}}}"
    if nama == "nroot" and len(args) >= 2:
        return rf"\sqrt[{_render(args[1])}]{{{_render(args[0])}}}"
    if nama == "abs" and len(args) >= 1:
        return rf"\left|{_render(args[0])}\right|"
    if nama in _FUNGSI_TRIG and len(args) >= 1:
        perintah = _PERINTAH_TRIG[nama]
        return f"{perintah}{_bungkus(_render(args[0]))}"

    argumen = ", ".join(_render(arg) for arg in args)
    if argumen:
        return rf"\operatorname{{{nama}}}{_bungkus(argumen)}"
    return rf"\operatorname{{{nama}}}"


def _render(node: _Node) -> str:
    if isinstance(node, _Num):
        return node.value.replace(",", "{,}")
    if isinstance(node, _Ident):
        kecil = node.name.lower()
        if kecil == "pi":
            return r"\pi"
        if kecil == "oo":
            return r"\infty"
        if kecil in _PERINTAH_TRIG:
            return _PERINTAH_TRIG[kecil]
        return node.name
    if isinstance(node, _Unary):
        isi = _render(node.operand)
        if isinstance(node.operand, _Unary) or (
            isinstance(node.operand, _Bin) and node.operand.op in {"+", "-"}
        ):
            isi = _bungkus(isi)
        return f"{node.op}{isi}"
    if isinstance(node, _Bin):
        if node.op in {"+", "-"}:
            return _render_tambah(node)
        if node.op in {"*", "imp"}:
            return _render_kali(node)
        if node.op == "/":
            return rf"\frac{{{_render(node.left)}}}{{{_render(node.right)}}}"
        if node.op == "^":
            return _render_pangkat(node)
        raise _GagalTampilan()
    if isinstance(node, _Call):
        return _render_panggilan(node)
    raise _GagalTampilan()


def buat_soal_latex_asli(
    ekspresi_str: str,
    variabel_latex: str,
    titik_latex: str,
) -> Optional[str]:
    """Mengubah input menjadi LaTeX dengan urutan dan bentuk asli pengguna.

    Mengembalikan None bila teks tidak dapat diterjemahkan; pemanggil dapat
    memakai bentuk LaTeX simbolik biasa sebagai cadangan.
    """
    try:
        teks = _normalisasi_tampilan(ekspresi_str)
        token = _tokenisasi(teks)
        pohon = _Parser(token).parse()
        isi_latex = _render(pohon)
        if not isi_latex:
            return None
        return rf"\lim_{{{variabel_latex} \to {titik_latex}}} {isi_latex}"
    except Exception:
        return None
