"""ESM-2 edit-rate model used by the standalone UniRef50 experiment."""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


@contextmanager
def _hf_load_report_silenced() -> Iterator[None]:
    """Suppress transformers' state-dict LOAD REPORT inside the block.

    The report is emitted through the transformers logger at WARNING level, so lifting the
    threshold to ERROR hides it. Genuine failures are unaffected: a size mismatch raises a
    RuntimeError before the report is ever built.
    """
    from transformers.utils import logging as hf_logging

    previous = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        yield
    finally:
        hf_logging.set_verbosity(previous)


def sinusoidal_embedding(t: float, dim: int) -> torch.Tensor:
    """Compute the standard sinusoidal embedding of a scalar time ``t`` in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t * freqs
    return torch.cat([torch.sin(args), torch.cos(args)])


class EvoFlowsModel(nn.Module):
    """ESM-2 trunk + FiLM time conditioning + shallow-MLP edit-rate heads (eqs 13-16). ``forward``."""

    def __init__(self, encoder: nn.Module, hidden_size: int, vocab_size: int, time_dim: int = 128,
                 lm_head: nn.Module | None = None, rate_head: str = "linear",
                 q_head: str = "fresh") -> None:
        """Wrap an ESM-style encoder with FiLM time conditioning and edit-rate heads."""
        if rate_head not in ("linear", "mlp"):
            raise ValueError(f"rate_head={rate_head!r}; options: linear, mlp")
        if q_head not in ("fresh", "esm_lm_head"):
            raise ValueError(f"q_head={q_head!r}; options: fresh, esm_lm_head")
        super().__init__()
        self.encoder = encoder
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.film = nn.Linear(hidden_size, 2 * hidden_size)

        def make_rate_head() -> nn.Module:
            if rate_head == "mlp":
                return nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.SiLU(),
                                     nn.Linear(hidden_size, 1))
            return nn.Linear(hidden_size, 1)

        self.rate_head, self.q_head = rate_head, q_head
        self.insert_lambda_head = make_rate_head()
        self.delete_lambda_head = make_rate_head()
        self.substitute_lambda_head = make_rate_head()
        if q_head == "esm_lm_head":
            if lm_head is None:
                raise ValueError("q_head='esm_lm_head' needs the trunk's lm_head; build via "
                                 "from_esm(), which loads EsmForMaskedLM rather than EsmModel")
            self.insert_q_head: nn.Module = copy.deepcopy(lm_head)
            self.substitute_q_head: nn.Module = copy.deepcopy(lm_head)
        else:
            self.insert_q_head = nn.Linear(hidden_size, vocab_size)
            self.substitute_q_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, t: float) -> tuple[torch.Tensor, ...]:
        """Predict per-position edit rates and token distributions for one sequence."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        h = self.encoder(input_ids=input_ids).last_hidden_state[0]  # (L, D)

        tau = self.time_mlp(sinusoidal_embedding(t, self.time_dim).to(h))  # (D,)
        gamma, beta = self.film(tau).chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta  # FiLM (eq 15)

        insert_lambda = nn.functional.softplus(self.insert_lambda_head(h)).squeeze(-1)
        delete_lambda = nn.functional.softplus(self.delete_lambda_head(h)).squeeze(-1)
        substitute_lambda = nn.functional.softplus(self.substitute_lambda_head(h)).squeeze(-1)
        insert_q = torch.softmax(self.insert_q_head(h), dim=-1)
        substitute_q = torch.softmax(self.substitute_q_head(h), dim=-1)
        return insert_lambda, insert_q, delete_lambda, substitute_lambda, substitute_q

    def forward_batch(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, times: "Sequence[float]"
    ) -> tuple[torch.Tensor, ...]:
        """Run the same computation as `forward`, over a padded batch of sequences. ``forward`` processes one."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B, L, D)

        # Stacked per-row rather than a vectorised sinusoidal_embedding, so the scalar path every
        # other caller uses is untouched. B is small; this is not hot.
        embedded = torch.stack([sinusoidal_embedding(float(t), self.time_dim) for t in times])
        tau = self.time_mlp(embedded.to(h))  # (B, D)
        gamma, beta = self.film(tau).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)  # FiLM (eq 15), per row

        insert_lambda = nn.functional.softplus(self.insert_lambda_head(h)).squeeze(-1)
        delete_lambda = nn.functional.softplus(self.delete_lambda_head(h)).squeeze(-1)
        substitute_lambda = nn.functional.softplus(self.substitute_lambda_head(h)).squeeze(-1)
        insert_q = torch.softmax(self.insert_q_head(h), dim=-1)
        substitute_q = torch.softmax(self.substitute_q_head(h), dim=-1)
        return insert_lambda, insert_q, delete_lambda, substitute_lambda, substitute_q

    @classmethod
    def from_esm(cls, model_name_or_path: str, time_dim: int = 128, rate_head: str = "linear",
                 q_head: str = "fresh") -> "EvoFlowsModel":
        """Build from a pretrained ESM-2 checkpoint (e.g. our MLM-continued trunk)."""
        from transformers import EsmForMaskedLM

        # EsmForMaskedLM rather than EsmModel: the latter drops `lm_head`, which eq 16 wants for the
        # Q heads, leaving Q randomly initialised.
        masked_lm = EsmForMaskedLM.from_pretrained(model_name_or_path)
        encoder = masked_lm.esm
        return cls(
            encoder,
            hidden_size=encoder.config.hidden_size,
            vocab_size=encoder.config.vocab_size,
            time_dim=time_dim,
            lm_head=masked_lm.lm_head,
            rate_head=rate_head,
            q_head=q_head,
        )

    @classmethod
    def load_trained(cls, output_folder: Path, time_dim: int = 128, rate_head: str = "linear",
                     q_head: str = "fresh", *, checkpoint_name: str = "evoflows_model.pt") -> "EvoFlowsModel":
        """Reload a trained model from its encoder directory and state dict."""
        folder = Path(output_folder)
        checkpoint = folder / checkpoint_name
        if not (folder / "encoder").is_dir() or not checkpoint.is_file():
            raise FileNotFoundError(
                f"{folder} is not a trained editor folder.\n\n"
                f"`load_trained` needs `encoder/` and `{checkpoint_name}` side by side."
            )
        # Silenced deliberately, and only here. An exported `encoder/` carries no masked-LM head, so
        # the EsmForMaskedLM load inside `from_esm` reports five `lm_head.*` tensors as newly
        # initialised. None of them survive this method: the strict `load_state_dict` below replaces
        # every parameter with a trained one (eq 16's Q heads arrive as `insert_q_head` and
        # `substitute_q_head`), and a key that really was missing raises there rather than warning.
        # Training keeps its reports -- it loads a trunk whose `lm_head` is the point of `esm_lm_head`.
        with _hf_load_report_silenced():
            model = cls.from_esm(str(folder / "encoder"), time_dim=time_dim,
                                 rate_head=rate_head, q_head=q_head)
        state = torch.load(checkpoint, map_location="cpu")

        if "insert_lambda_head.0.weight" in state and model.rate_head != "mlp":
            raise RuntimeError(f"{output_folder} was trained with rate_head='mlp'")
        if "insert_lambda_head.weight" in state and model.rate_head != "linear":
            raise RuntimeError(f"{output_folder} was trained with rate_head='linear'")

        # Strip pooler keys if present from earlier checkpoint formats.
        pooler_keys = [k for k in state if k.startswith("encoder.pooler.")]
        for key in pooler_keys:
            del state[key]
        if pooler_keys:
            from editjumps.core.utils import get_logger

            get_logger(__file__).info(
                f"dropped {len(pooler_keys)} unused encoder-pooler tensor(s) from {output_folder}"
            )
        model.load_state_dict(state)
        return model
