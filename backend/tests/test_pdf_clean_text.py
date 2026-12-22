"""PDF text must be safe for PostgreSQL TEXT, which rejects NUL bytes."""
from core.document_pipeline import clean_text


def test_clean_text_strips_control_chars_but_keeps_layout():
    raw = "Eq. (1)\x00 C(r) = \x01sum\x02\tT\x7f_i\nnext line\r\n"
    out = clean_text(raw)
    assert "\x00" not in out
    assert not any(ord(c) < 32 and c not in "\t\n\r" for c in out)
    assert "\x7f" not in out
    assert "\t" in out and "\n" in out and "\r\n" in out
    assert "C(r) =" in out and "next line" in out
