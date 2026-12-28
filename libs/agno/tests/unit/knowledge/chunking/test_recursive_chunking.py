"""Tests for RecursiveChunking at the end of a document."""

import pytest

from agno.knowledge.chunking.recursive import RecursiveChunking
from agno.knowledge.document.base import Document


def test_long_document_still_chunks_with_overlap_and_no_duplication():
    """Test that a long document chunks with overlap and no duplicate tail."""
    strategy = RecursiveChunking(chunk_size=20, overlap=5)
    doc = Document(name="long", content="a" * 100)

    chunks = strategy.chunk(doc)

    assert [len(c.content) for c in chunks] == [20, 20, 20, 20, 20, 20, 10]


def test_last_chunk_ends_the_document_and_repeats_no_earlier_chunk():
    """Test that the final chunk reaches the end and is not a repeat."""
    content = "".join(f"{index:04d}" for index in range(75))
    strategy = RecursiveChunking(chunk_size=100, overlap=20)
    doc = Document(name="long", content=content)

    chunks = strategy.chunk(doc)

    assert content.endswith(chunks[-1].content)
    for position, chunk in enumerate(chunks):
        assert not any(chunk.content in earlier.content for earlier in chunks[:position])


@pytest.mark.parametrize("separator", ["\n", "."])
@pytest.mark.parametrize("overlap", [50, 100, 150])
def test_short_heading_does_not_drop_following_text(separator, overlap):
    """Test that a short separator-delimited chunk does not make the next chunk skip text."""
    words = [f"word{index:03d}" for index in range(300)]
    content = "Intro" + separator + " ".join(words)
    strategy = RecursiveChunking(chunk_size=1000, overlap=overlap)

    chunks = strategy.chunk(Document(content=content))

    missing = [word for word in words if not any(word in c.content for c in chunks)]
    assert missing == []
    assert all(len(c.content) <= 1000 for c in chunks)
