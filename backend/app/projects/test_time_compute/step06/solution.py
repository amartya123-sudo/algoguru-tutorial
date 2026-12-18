import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_num_threads(1)


class ProcessRewardModel(nn.Module):
    """MLP Process Reward Model scoring intermediate reasoning step transitions."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        mid_dim = max(4, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw scalar logits of shape (B, 1) from step feature vectors."""
        inp = x.unsqueeze(0) if x.dim() == 1 else x
        return self.net(inp)

    def predict_step_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return step correctness probabilities in (0, 1) with shape (B,) under torch.no_grad()."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                probs = torch.sigmoid(self.forward(x)).squeeze(-1)
        finally:
            if was_training:
                self.train()
        return probs


if __name__ == "__main__":
    model = ProcessRewardModel(input_dim=8, hidden_dim=32)
    sample_x = torch.randn(4, 8)
    logits = model(sample_x)
    probs = model.predict_step_probs(sample_x)
    assert logits.shape == (4, 1)
    assert probs.shape == (4,)
    assert ((probs > 0.0) & (probs < 1.0)).all()
    print("Logits shape:", logits.shape, "Probs:", probs)
