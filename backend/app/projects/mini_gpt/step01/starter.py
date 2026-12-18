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
        # TODO: Extract sorted unique characters from text, store self.chars,
        # self.vocab_size, self.stoi (char -> int), and self.itos (int -> char).
        raise NotImplementedError("Implement CharTokenizer.__init__")

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of integer token IDs."""
        # TODO: Map each character in text to its integer ID using self.stoi.
        raise NotImplementedError("Implement CharTokenizer.encode")

    def decode(self, token_ids: list[int]) -> str:
        """Convert a sequence of integer token IDs back into a string."""
        # TODO: Map each integer ID back to its character using self.itos and join.
        raise NotImplementedError("Implement CharTokenizer.decode")


if __name__ == "__main__":
    corpus = load_corpus()
    tokenizer = CharTokenizer(corpus)
    sample = "Attention masks future tokens."
    ids = tokenizer.encode(sample)
    restored = tokenizer.decode(ids)
    assert restored == sample
    print(f"Vocab size: {tokenizer.vocab_size}, Sample IDs: {ids[:10]}")
