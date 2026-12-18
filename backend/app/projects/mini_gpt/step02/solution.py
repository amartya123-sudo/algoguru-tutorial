from pathlib import Path
import torch

torch.manual_seed(42)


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


class CharTokenizer:
    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: idx for idx, ch in enumerate(self.chars)}
        self.itos = {idx: ch for idx, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.itos[int(idx)] for idx in token_ids)


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random context windows x and +1 shifted next-token targets y."""
    if len(data) <= block_size:
        raise ValueError(
            f"Sequence length ({len(data)}) must exceed block_size ({block_size})."
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts]).to(torch.long)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts]).to(torch.long)
    return x, y


if __name__ == "__main__":
    text = (DATA_DIR / "tiny_corpus.txt").read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    x, y = get_batch(tokens, block_size=32, batch_size=8)
    assert x.shape == (8, 32) and y.shape == (8, 32)
    assert torch.equal(y[:, :-1], x[:, 1:])
    print("x shape:", x.shape, "y shape:", y.shape)
    print("Sample x[0]:", repr(tokenizer.decode(x[0].tolist())))
    print("Sample y[0]:", repr(tokenizer.decode(y[0].tolist())))
