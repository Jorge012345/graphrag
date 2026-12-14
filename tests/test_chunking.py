import pytest

from app.services.chunking import split_text


def test_empty_text_returns_no_chunks():
    assert split_text("   \n ", chunk_size=10, overlap=2) == []


def test_short_text_is_a_single_chunk():
    assert split_text("one two three", chunk_size=10, overlap=2) == ["one two three"]


def test_chunks_overlap_and_cover_all_words():
    words = [f"w{i}" for i in range(10)]
    chunks = split_text(" ".join(words), chunk_size=4, overlap=1)

    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (5, 5), (5, -1)])
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)
