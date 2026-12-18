import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_num_threads(1)


class ProcessRewardModel(nn.Module):
    """MLP Process Reward Model scoring intermediate reasoning step transitions.

    forward(x) returns raw unnormalized logits of shape (B, 1) suitable for BCEWithLogitsLoss.
    predict_step_probs(x) applies sigmoid under torch.no_grad() and returns shape (B,).
    """

    def __init__(self, input_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        # TODO: Build an MLP mapping input_dim -> hidden_dim -> max(4, hidden_dim // 2) -> 1
        # using nn.Linear and nn.ReLU activations, outputting raw logits (no final Sigmoid).
        raise NotImplementedError("Implement ProcessRewardModel.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw scalar logits of shape (B, 1) from step feature vectors."""
        # TODO: Handle optional 1D (input_dim,) input by unsqueezing to (1, input_dim) and run self.net.
        raise NotImplementedError("Implement ProcessRewardModel.forward")

    def predict_step_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return step correctness probabilities in (0, 1) with shape (B,) under torch.no_grad()."""
        # TODO: Switch temporarily to eval() mode, run forward under torch.no_grad(),
        # apply torch.sigmoid(...).squeeze(-1), and restore original training mode.
        raise NotImplementedError("Implement ProcessRewardModel.predict_step_probs")


if __name__ == "__main__":
    model = ProcessRewardModel(input_dim=8, hidden_dim=32)
    sample_x = torch.randn(4, 8)
    logits = model(sample_x)
    probs = model.predict_step_probs(sample_x)
    print("Logits shape:", logits.shape, "Probs:", probs)
