from pathlib import Path


def resolve_data_dir() -> Path:
    candidates = [
        Path("app/project_data/mini_gpt"),
        Path("tutorials/mini_gpt/data"),
        Path("data"),
    ]
    if "__file__" in globals():
        here = Path(__file__).resolve()
        candidates.append(here.parent.parent / "data")
        candidates.append(here.parent.parent.parent.parent / "project_data" / "mini_gpt")
    candidates.append(Path("/app/app/project_data/mini_gpt"))
    for candidate in candidates:
        if (candidate / "tiny_corpus.txt").exists():
            return candidate
    return Path("/app/app/project_data/mini_gpt")


DATA_DIR = resolve_data_dir()


def load_corpus(filename: str = "tiny_corpus.txt") -> str:
    """Load the bundled training text corpus."""
    return (DATA_DIR / filename).read_text(encoding="utf-8")


class CharTokenizer:
    """Deterministic character-level tokenizer backed by a sorted vocabulary."""

    def __init__(self, text: str) -> None:
        self.chars: list[str] = sorted(set(text))
        self.vocab_size: int = len(self.chars)
        self.stoi: dict[str, int] = {ch: idx for idx, ch in enumerate(self.chars)}
        self.itos: dict[int, str] = {idx: ch for idx, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of integer token IDs."""
        ids: list[int] = []
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(f"Unknown character {ch!r} not in vocabulary")
            ids.append(self.stoi[ch])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        """Convert a sequence of integer token IDs back into a string."""
        chars: list[str] = []
        for raw_idx in token_ids:
            idx = int(raw_idx)
            if idx not in self.itos:
                raise ValueError(f"Unknown token ID {idx} out of range")
            chars.append(self.itos[idx])
        return "".join(chars)


if __name__ == "__main__":
    corpus = load_corpus()
    tokenizer = CharTokenizer(corpus)
    sample = "Attention masks future tokens."
    ids = tokenizer.encode(sample)
    restored = tokenizer.decode(ids)
    assert restored == sample
    assert tokenizer.decode([]) == ""
    print(f"Vocab size: {tokenizer.vocab_size}, Sample IDs: {ids[:10]}")
