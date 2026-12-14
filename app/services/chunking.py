"""Split text into overlapping word windows."""


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Return chunks of at most `chunk_size` words, consecutive chunks sharing `overlap` words."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    last_start = max(len(words) - overlap, 1)
    return [" ".join(words[start : start + chunk_size]) for start in range(0, last_start, step)]
