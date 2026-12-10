from datetime import UTC, datetime

import pytest

from app.rag import format_catalog, looks_french
from app.store import StoredDocument

NOW = datetime.now(UTC)


@pytest.mark.parametrize(
    ("question", "french"),
    [
        ("liste ce que tu vois", True),
        ("quel document est-ce ?", True),
        ("Résume", True),
        ("CV ?", True),  # no signal: the interface is French
        ("Best pancake recipe?", False),
        ("What is this document about?", False),
        ("list what you see", False),
    ],
)
def test_looks_french(question, french):
    assert looks_french(question) is french


def test_catalog_names_documents_and_their_scope():
    docs = [
        StoredDocument("1", "cv.pdf", "application/pdf", 900, 4, NOW, session_id="s"),
        StoredDocument("2", "guide.md", "text/markdown", 300, 9, NOW),
    ]
    text = format_catalog(docs)
    assert "cv.pdf (4 parts, uploaded by this user for a trial)" in text
    assert "guide.md (9 parts, shared demo document)" in text
