import os
from pathlib import Path

import pytest

from unmix.chunk import chunk_documents
from unmix.ingest import ingest_wiki

REPO_ROOT = Path(__file__).resolve().parents[1]
WIKI = REPO_ROOT / "ext" / "wiki"


@pytest.mark.integration
def test_ingest_chunk_wiki():
    if os.environ.get("UNMIX_WIKI", "") != "1":
        pytest.skip("set UNMIX_WIKI=1 to run wiki integration test")
    if not WIKI.is_dir():
        pytest.skip("ext/wiki not present")
    mf = int(os.environ.get("UNMIX_MAX_FILES", "5"))
    docs = ingest_wiki(WIKI, max_files=mf)
    assert len(docs) >= 1
    chunks = chunk_documents(docs, min_chunk_len=20)
    assert len(chunks) >= 1
