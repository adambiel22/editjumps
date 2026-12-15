"""Prepare a deterministic training subset of a UniRef50 FASTA snapshot."""

import gzip
import hashlib
import heapq
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser

from editjumps.core.sequences import AA


def sha256_file(path: Path) -> str:
    """Hash the exact bytes of a source or output file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(
    fasta: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True)],
    release: Annotated[str, typer.Option(help="UniRef release ID from the source release note.")],
    source_url: Annotated[str, typer.Option()],
    output_dir: Annotated[Path, typer.Option(help="New directory for FASTA, IDs, and manifest.")],
    count: Annotated[int, typer.Option(min=1)] = 100_000,
    max_length: Annotated[int, typer.Option(min=1)] = 256,
    expected_records: Annotated[int | None, typer.Option(min=1)] = None,
) -> None:
    """Select the smallest SHA-256 ID hashes among eligible UniRef50 records."""
    if output_dir.exists():
        raise typer.BadParameter(f"output already exists: {output_dir}", param_hint="--output-dir")

    records_seen = eligible = 0
    # Negative ranks make the worst retained item the root of the min-heap.
    selected: list[tuple[int, str, str]] = []
    open_fasta = gzip.open if fasta.suffix == ".gz" else open
    with open_fasta(fasta, "rt", encoding="utf-8") as handle:
        for title, sequence in SimpleFastaParser(handle):
            records_seen += 1
            if records_seen % 10_000_000 == 0:
                typer.echo(f"Scanned {records_seen:,} source records", err=True)
            identifier = title.split(maxsplit=1)[0] if title else ""
            if not identifier.startswith("UniRef50_"):
                raise typer.BadParameter(f"invalid UniRef50 ID at record {records_seen}", param_hint="--fasta")
            if not 1 <= len(sequence) <= max_length or not sequence.isascii():
                continue
            sequence = sequence.upper()
            if not set(sequence) <= AA:
                continue
            eligible += 1
            rank = -int.from_bytes(hashlib.sha256(identifier.encode()).digest(), "big")
            if len(selected) < count:
                heapq.heappush(selected, (rank, identifier, sequence))
            elif rank >= selected[0][0]:
                heapq.heappushpop(selected, (rank, identifier, sequence))

    if expected_records is not None and records_seen != expected_records:
        raise typer.BadParameter(f"expected {expected_records:,} source records, found {records_seen:,}",
                                 param_hint="--fasta")
    if len(selected) != count:
        raise typer.BadParameter(f"requested {count:,} records, found {eligible:,} eligible", param_hint="--count")

    ordered = sorted(selected, key=lambda record: (-record[0], record[1]))
    if len({identifier for _, identifier, _ in ordered}) != count:
        raise typer.BadParameter("subset contains duplicate UniRef50 IDs", param_hint="--fasta")
    source_sha256 = sha256_file(fasta)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "subset"
        staged.mkdir()
        fasta_output = staged / "train.fasta"
        ids_output = staged / "ids.txt"
        with fasta_output.open("w", encoding="ascii", newline="\n") as fasta_handle, \
             ids_output.open("w", encoding="ascii", newline="\n") as ids_handle:
            for _, identifier, sequence in ordered:
                fasta_handle.write(f">{identifier}\n{sequence}\n")
                ids_handle.write(f"{identifier}\n")

        manifest = {
            "dataset": "UniRef50",
            "release": release,
            "source_url": source_url,
            "source_sha256": source_sha256,
            "source_records": records_seen,
            "eligible_records": eligible,
            "selected_records": count,
            "max_length": max_length,
            "alphabet": "".join(sorted(AA)),
            "selection": "Sort eligible records by SHA-256 of their UTF-8 UniRef50 ID, then ID. Keep the first N.",
            "files": {path.name: {"sha256": sha256_file(path)} for path in (fasta_output, ids_output)},
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output_dir)

    typer.echo(f"Wrote {count:,} of {eligible:,} eligible records to {output_dir}")


if __name__ == "__main__":
    typer.run(main)
