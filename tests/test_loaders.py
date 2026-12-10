import pytest

from app.loaders import UnsupportedFile, extract_text, split_text


def test_markdown_and_text_are_decoded():
    assert extract_text("a.md", "# Titre\nCafé".encode()) == "# Titre\nCafé"
    assert extract_text("a.TXT", b"hello") == "hello"


def test_unknown_extension_is_rejected():
    with pytest.raises(UnsupportedFile):
        extract_text("a.docx", b"...")


def test_broken_pdf_is_rejected():
    with pytest.raises(UnsupportedFile):
        extract_text("a.pdf", b"not a pdf")


def test_split_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share some words thanks to the overlap
    assert set(chunks[0].split()[-3:]) & set(chunks[1].split())
