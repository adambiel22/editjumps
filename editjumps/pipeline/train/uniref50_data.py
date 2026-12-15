"""A manifest-backed, single-sequence dataset for unconditional Edit Flows."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterator
from itertools import accumulate
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

from Bio.SeqIO.FastaIO import SimpleFastaParser

from editjumps.core.edit_flows.alignment import needleman_wunsch
from editjumps.core.edit_flows.path import mixture_path, strip_epsilon
from editjumps.core.edit_flows.stages import EditFlowConfig
from editjumps.core.sequences import AA
from editjumps.pipeline.preprocess.pretrain.uniref50 import sha256_file

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase  # ty: ignore[unresolved-import]


class TrainingExample(TypedDict):
    """An intermediate state, endpoint, and the interpolation schedule values."""

    x_t: list[int]
    z_t: list[int]
    z_1: list[int]
    t: float
    kappa: float
    dkappa: float


class UniformSequencePrior:
    """Draw a length according to record counts and each token uniformly."""

    def __init__(self, length_counts: dict[int, int]) -> None:
        """Store the empirical length histogram and prepare weighted sampling."""
        self.length_counts = dict(sorted(length_counts.items()))
        self.lengths = tuple(self.length_counts)
        self.cumulative_counts = tuple(accumulate(self.length_counts.values()))

    def sample(self, alphabet: tuple[int, ...], rng: random.Random) -> list[int]:
        """Draw a noise sequence independently of its eventual target."""
        if len(self.lengths) == 1:
            length = self.lengths[0]
        else:
            length = rng.choices(self.lengths, cum_weights=self.cumulative_counts)[0]
        return [rng.choice(alphabet) for _ in range(length)]


def protein_token_ids(tokenizer: PreTrainedTokenizerBase) -> tuple[int, dict[str, int]]:
    """Return the leading special token and standard amino acid IDs."""
    vocab = tokenizer.get_vocab()
    tokens = {residue: vocab[residue] for residue in sorted(AA)}
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.cls_token_id  # ESM uses <cls> as its leading token.
    if bos is None:
        raise ValueError("the tokenizer must have a BOS or CLS token")
    if len(set(tokens.values())) != len(AA) or bos in tokens.values():
        raise ValueError("the tokenizer must represent each standard amino acid with a distinct ID")
    return bos, tokens


class UniRef50Dataset:
    """Read pinned sequences and sample paths from empirical-length uniform noise."""

    def __init__(
        self,
        manifest_path: Path,
        tokenizer: PreTrainedTokenizerBase,
        config: EditFlowConfig,
        val_frac: float,
        seed: int,
    ) -> None:
        """Verify the manifest and read the complete pilot subset."""
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.max_length = self.manifest["max_length"]
        if self.manifest["dataset"] != "UniRef50" or not 1 <= self.max_length <= 256:
            raise ValueError("expected a UniRef50 manifest with a length cap in [1, 256]")
        for name in ("train.fasta", "ids.txt"):
            path = manifest_path.with_name(name)
            if sha256_file(path) != self.manifest["files"][name]["sha256"]:
                raise ValueError(f"{path} does not match the dataset manifest")

        self.sequences: list[str] = []
        identifiers: list[str] = []
        with manifest_path.with_name("train.fasta").open(encoding="ascii") as handle:
            for identifier, sequence in SimpleFastaParser(handle):
                if not 1 <= len(sequence) <= self.max_length or not set(sequence) <= AA:
                    raise ValueError(f"invalid protein sequence for {identifier}")
                identifiers.append(identifier)
                self.sequences.append(sequence)
        expected_ids = manifest_path.with_name("ids.txt").read_text(encoding="ascii").splitlines()
        if (
            not identifiers
            or len(identifiers) != self.manifest["selected_records"]
            or identifiers != expected_ids
            or len(set(identifiers)) != len(identifiers)
        ):
            raise ValueError("the FASTA records, selected count, and IDs do not agree")
        self.bos, self.tokens = protein_token_ids(tokenizer)
        self.alphabet = tuple(self.tokens.values())
        self.train_indices, self.val_indices = self._split(val_frac, seed)
        self.prior = UniformSequencePrior(Counter(len(self.sequences[i]) for i in self.train_indices))
        self.alignment_seconds = 0.0
        self.schedule = config.schedule_fn()
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        """Return the number of selected records."""
        return len(self.sequences)

    def __getitem__(self, index: int) -> TrainingExample:
        """Return a freshly sampled, time-conditioned edit path for one record."""
        target = [self.tokens[residue] for residue in self.sequences[index]]
        source = self.prior.sample(self.alphabet, self.rng)
        start = perf_counter()
        z0, z1 = needleman_wunsch(source, target)
        self.alignment_seconds += perf_counter() - start
        z0.insert(0, self.bos)
        z1.insert(0, self.bos)
        t = self.rng.random()
        kappa, dkappa = self.schedule(t)
        z_t = mixture_path(z0, z1, kappa, self.rng)
        return {
            "x_t": strip_epsilon(z_t),
            "z_t": z_t,
            "z_1": z1,
            "t": t,
            "kappa": kappa,
            "dkappa": dkappa,
        }

    def _split(self, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
        """Assign identical sequences to the same side of the held-out split."""
        groups: dict[str, list[int]] = {}
        for idx, sequence in enumerate(self.sequences):
            groups.setdefault(sequence, []).append(idx)
        sequences = list(groups)
        random.Random(seed).shuffle(sequences)
        n_val = min(len(sequences) - 1, max(1, round(len(sequences) * val_frac))) if val_frac else 0
        train = [idx for sequence in sequences[n_val:] for idx in groups[sequence]]
        val = [idx for sequence in sequences[:n_val] for idx in groups[sequence]]
        return train, val


def shuffled_epochs(indices: list[int], seed: int) -> Iterator[int]:
    """Visit each training record once per epoch in a seeded, shuffled order."""
    rng = random.Random(seed)
    order = indices.copy()
    while True:
        rng.shuffle(order)
        yield from order
