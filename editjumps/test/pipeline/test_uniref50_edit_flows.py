"""Regression coverage for the standalone UniRef50 generator."""

import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from Bio.SeqIO.FastaIO import SimpleFastaParser

from editjumps.core.edit_flows import inference
from editjumps.core.sequences import AA
from editjumps.pipeline.train.uniref50_edit_flows import Device, generate


def test_generate_preserves_completed_sequences_over_256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long completed trajectory is exported in full on its first attempt."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from editjumps.core.edit_flows.model import EvoFlowsModel

    tokenizer = SimpleNamespace(
        bos_token_id=0, get_vocab=lambda: {aa: i for i, aa in enumerate(sorted(AA), 1)},
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda _path: tokenizer)
    monkeypatch.setattr(EvoFlowsModel, "load_trained", lambda *_args, **_kwargs: Mock())
    settings = {
        "mlflow_run_id": "test-run", "source_prior": "training_length_distribution_uniform_standard_amino_acids",
        "source_length_counts": {"256": 1}, "max_length": 256, "max_intermediate_length": 512,
        "rate_head": "linear", "q_head": "fresh", "checkpoint": "uniref50_model.pt",
    }
    (tmp_path / "training.json").write_text(json.dumps(settings), encoding="utf-8")

    def finish(
        source: list[int], _rates: inference.RateFn, _rng: random.Random, *, max_events: int, max_len: int,
    ) -> tuple[list[int], None]:
        assert len(source) == 257
        assert max_events == 4096
        assert max_len == 513
        return [source[0], *([0] * 300)], None

    monkeypatch.setattr(inference, "gillespie_trace", finish)
    generate(tmp_path, count=1, device=Device.cpu)

    with (tmp_path / "generation/generated.fasta").open(encoding="ascii") as handle:
        assert list(SimpleFastaParser(handle)) == [("uniref50_edit_flows_0001", "A" * 300)]
    record = json.loads((tmp_path / "generation/generation.json").read_text(encoding="utf-8"))
    assert record["attempts"] == 1
    assert record["max_length"] == 512
