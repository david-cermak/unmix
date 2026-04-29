from unmix.chunk import chunk_documents, strip_frontmatter


def test_strip_frontmatter():
    raw = "---\ntitle: x\n---\n\nBody here.\n"
    assert strip_frontmatter(raw).strip().startswith("Body")


def test_chunk_paragraphs_and_min_len():
    docs = [
        {
            "path": "/a.md",
            "raw_text": "Short\n\n"
            + "This paragraph is definitely longer than twenty characters.\n\n"
            + "Another long paragraph here for the wiki chunker test case.",
        }
    ]
    chunks = chunk_documents(docs, min_chunk_len=20)
    texts = [c["text"] for c in chunks]
    assert any("longer than twenty" in t for t in texts)
    assert all(len(c["text"]) >= 20 for c in chunks)
