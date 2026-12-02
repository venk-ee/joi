


import re

COMMON_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "vs.", "etc.", "e.g.", "i.e.", "st.", "ave.", "gen.",
    "u.s.", "u.k.", "a.m.", "p.m.", "ph.d.",
}

PUNCTUATION_REGEX = re.compile(r"""((?:[.!?]+['")\]”’]*\s+)|(?:\n+))""")
HAS_ALNUM_REGEX = re.compile(r"[a-zA-Z0-9]")
MAX_TTS_CHARS = 350
CLAUSE_SEPARATORS = (", ", "; ", ": ", " - ", " ")

_TTS_SANITIZE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"!?\[([^\]]*)\]\([^)]+\)"), r"\1"),
    (re.compile(r"https?://\S+"), ""),
    (re.compile(r"(?m)^\s*[-_*]{3,}\s*$"), ""),
    (re.compile(r"(?m)^(?:\s*(?:>+|-+)\s+)+"), ""),
    (re.compile(r"[*`#~]+"), ""),
    (re.compile(r"(?<!\w)_|_(?!\w)"), ""),
)


def has_speakable_text(text: str) -> bool:
    """Return True if text contains at least one alphanumeric character."""
    return bool(HAS_ALNUM_REGEX.search(text))


def sanitize_for_tts(text: str) -> str:
    """Strip markdown formatting and URLs so TTS does not read symbols aloud."""
    cleaned = text
    for pattern, replacement in _TTS_SANITIZE_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    normalized = " ".join(cleaned.split())
    return normalized if has_speakable_text(normalized) else ""


def split_long_text(text: str, max_chars: int = MAX_TTS_CHARS) -> list[str]:
    """Split text exceeding max_chars at clause or word boundaries."""
    remaining = " ".join(text.split())
    if len(remaining) <= max_chars:
        return [remaining] if remaining else []

    min_split_pos = max_chars // 3
    chunks: list[str] = []
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = -1
        for sep in CLAUSE_SEPARATORS:
            idx = window.rfind(sep)
            if idx > min_split_pos:
                split_at = idx + len(sep)
                break
        if split_at == -1:
            split_at = max_chars
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks

class SentenceChunker:
    def __init__(self) -> None:
        self._buffer: str = ""

    def feed(self, token: str) -> list[str]:
        self._buffer += token
        sentences: list[str] = []
        start_pos = 0

        while True:
            match = PUNCTUATION_REGEX.search(self._buffer, start_pos)
            if not match:
                break

            candidate = self._buffer[:match.end()].strip()
            if self._is_false_boundary(candidate):
                start_pos = match.end()
                continue
            if has_speakable_text(candidate):
                sentences.append(candidate)
            
            self._buffer = self._buffer[match.end():].lstrip()

            start_pos = 0
            
        return sentences

    def flush(self) -> str | None:
        remaining = self._buffer.strip()
        self._buffer = ""
        
        return remaining if has_speakable_text(remaining) else None

    def _is_false_boundary(self, candidate: str) -> bool:
        """Checks if punctuation belongs to a decimal, abbreviation, list marker, or ellipsis."""
        return (
            self._is_decimal(candidate)
            or self._is_abbreviation(candidate)
            or self._is_numbered_list(candidate)
            or self._is_ellipsis(candidate)
        )

    def _is_decimal(self, candidate: str) -> bool:
        return bool(re.search(r"\d+\.\d+$", candidate))

    def _is_abbreviation(self, candidate: str) -> bool:
        words = candidate.lower().split()
        if not words:
            return False
        last_word = words[-1].lstrip("(\"'[“‘")
        return last_word in COMMON_ABBREVIATIONS

    def _is_numbered_list(self, candidate: str) -> bool:
        return bool(re.search(r"(?:^|\n)\s*\d+\.$", candidate))

    def _is_ellipsis(self, candidate: str) -> bool:
        return candidate.endswith("...")

if __name__ == "__main__":
    chunker = SentenceChunker()
    print(chunker.feed("Hello, world!"))
    print(chunker.feed("This is a test."))
    print(chunker.flush())
    print(chunker.feed("Mr. Smith went to the store."))
    print(chunker.flush())
    print(chunker.feed("The price is $10.50."))
    print(chunker.flush())