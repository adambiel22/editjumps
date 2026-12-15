"""Train and sample the unconditional UniRef50 Edit Flows pilot."""

import json
import math
import random
from enum import Enum
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, cast

import typer

app = typer.Typer(no_args_is_help=True)


class Device(str, Enum):
    """Supported execution devices."""

    cuda = "cuda"
    cpu = "cpu"


def _check_device(device: Device) -> None:
    import torch  # ty: ignore[unresolved-import]

    if device == Device.cuda and not torch.cuda.is_available():
        raise typer.BadParameter("CUDA is unavailable. Use --device cpu for a local smoke test.",
                                 param_hint="--device")


@app.command()
def train(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_folder: Annotated[Path, typer.Option()],
    max_steps: Annotated[int, typer.Option(min=1)],
    model_name: str = "data/pretrain/base_checkpoints/esm2_t12_35M_UR50D",
    batch_size: Annotated[int, typer.Option(min=1)] = 2,
    lr: float = 1e-4,
    seed: Annotated[int, typer.Option(min=0)] = 0,
    val_frac: float = 0.05,
    eval_steps: Annotated[int, typer.Option(min=1)] = 500,
    val_examples: Annotated[int, typer.Option(min=1)] = 32,
    device: Device = Device.cuda,
) -> None:
    """Train an unconditional editor on a verified UniRef50 subset."""
    import mlflow
    import torch  # ty: ignore[unresolved-import]
    from torch.nn.utils.rnn import pad_sequence  # ty: ignore[unresolved-import]
    from transformers import AutoTokenizer, EsmModel  # ty: ignore[unresolved-import]

    from editjumps.core.edit_flows.loss import edit_flow_loss
    from editjumps.core.edit_flows.model import EvoFlowsModel
    from editjumps.core.edit_flows.stages import EditFlowConfig
    from editjumps.core.utils import get_logger, start_mlflow_run
    from editjumps.pipeline.train.uniref50_data import TrainingExample, UniRef50Dataset, shuffled_epochs

    _check_device(device)
    if not math.isfinite(lr) or lr <= 0:
        raise typer.BadParameter("must be finite and positive", param_hint="--lr")
    if not 0 <= val_frac < 1:
        raise typer.BadParameter("must be in [0, 1)", param_hint="--val-frac")
    if output_folder.exists():
        raise typer.BadParameter("choose a new run directory", param_hint="--output-folder")

    logger = get_logger(__file__)
    config = EditFlowConfig(path="needleman_wunsch", schedule="cubic", sampler="gillespie")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer is None:
        raise RuntimeError(f"could not load the tokenizer from {model_name}")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("the tokenizer must have a padding token")
    dataset = UniRef50Dataset(manifest, tokenizer, config, val_frac, seed)
    train_idx, val_idx = dataset.train_indices, dataset.val_indices
    indices = shuffled_epochs(train_idx, seed)
    # Fix the held-out edit paths so validation compares the weights at each step.
    val_rng = random.Random(seed + 1)
    heldout = [dataset[i] for i in val_rng.sample(val_idx, min(len(val_idx), val_examples))]
    heldout_alignment_seconds = dataset.alignment_seconds
    logger.info(f"{len(dataset)} records → {len(train_idx)} train / {len(val_idx)} validation on {device.value}")

    torch.manual_seed(seed)
    torch_device = torch.device(device.value)
    if device == Device.cuda:
        torch.cuda.reset_peak_memory_stats(torch_device)
    model = EvoFlowsModel.from_esm(model_name, rate_head=config.rate_head, q_head=config.q_head).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    grad_clip = 1.0
    checkpoint = "uniref50_model.pt"
    settings = {
        **config.as_dict(),
        "dataset": "UniRef50", "release": dataset.manifest["release"], "n_sequences": len(dataset),
        "n_train_sequences": len(train_idx), "n_val_sequences": len(val_idx),
        "max_length": dataset.max_length, "max_intermediate_length": 2 * dataset.max_length,
        "source_prior": "training_length_distribution_uniform_standard_amino_acids",
        "alignment_backend": "python", "model_name": model_name, "seed": seed, "device": device.value,
        "accelerator": torch.cuda.get_device_name(torch_device) if device == Device.cuda else device.value,
        "torch_version": str(torch.__version__), "max_steps": max_steps, "batch_size": batch_size, "lr": lr,
        "grad_clip": grad_clip, "val_frac": val_frac, "eval_steps": eval_steps, "val_examples": len(heldout),
    }

    def batch_loss(examples: list[TrainingExample]) -> torch.Tensor:
        rows = [torch.tensor(example["x_t"], device=torch_device) for example in examples]
        tokens = pad_sequence(rows, batch_first=True, padding_value=pad_id)
        rates = model.forward_batch(tokens, tokens.ne(pad_id), [example["t"] for example in examples])
        losses = [
            edit_flow_loss(
                example["z_t"], example["z_1"], example["kappa"], example["dkappa"],
                *(rate[row, :len(rows[row])] for rate in rates),
            )
            for row, example in enumerate(examples)
        ]
        return torch.stack(losses).mean()

    with start_mlflow_run("editjumps-uniref50-edit-flows", run_name=output_folder.name) as run:
        mlflow.log_params(settings)
        best_state = None
        best_val = math.inf
        saved_step = max_steps
        started = perf_counter()
        model.train()
        for step in range(1, max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss([dataset[next(indices)] for _ in range(batch_size)])
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            loss_value = loss.item()
            if not (math.isfinite(loss_value) and math.isfinite(grad_norm.item())):
                raise RuntimeError(f"non-finite loss or gradients at step {step}")
            optimizer.step()

            if step == 1 or step % 10 == 0 or step == max_steps:
                mlflow.log_metric("loss", loss_value, step=step)
                logger.info(f"step {step}/{max_steps} loss {loss_value:.3f}")
            if heldout and (step == 1 or step % eval_steps == 0 or step == max_steps):
                model.eval()
                with torch.no_grad():
                    total = 0.0
                    for start in range(0, len(heldout), batch_size):
                        chunk = heldout[start:start + batch_size]
                        total += batch_loss(chunk).item() * len(chunk)
                model.train()
                val_loss = total / len(heldout)
                mlflow.log_metric("val_loss", val_loss, step=step)
                if val_loss < best_val:
                    best_val, saved_step = val_loss, step
                    best_state = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}

        elapsed = perf_counter() - started
        alignment_seconds = dataset.alignment_seconds - heldout_alignment_seconds
        logger.info(f"training alignment took {alignment_seconds:.3f}s of {elapsed:.3f}s")
        mlflow.log_metric("alignment_seconds", alignment_seconds)
        if heldout and best_state is None:
            raise RuntimeError("no finite validation loss was recorded")
        if best_state is not None and saved_step != max_steps:
            model.load_state_dict(best_state)
        record = {
            **settings, "mlflow_run_id": run.info.run_id, "optimizer_steps": max_steps,
            "saved_weights_from_step": saved_step, "checkpoint": checkpoint, "seconds": elapsed,
            "examples_per_second": max_steps * batch_size / elapsed,
            "alignment_seconds": alignment_seconds,
            "source_length_counts": dataset.prior.length_counts,
        }
        if device == Device.cuda:
            record["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(torch_device)

        output_folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_folder.parent) as tmp:
            staged = Path(tmp) / "run"
            staged.mkdir()
            cast(EsmModel, model.encoder).save_pretrained(staged / "encoder")
            tokenizer.save_pretrained(staged / "encoder")
            torch.save(model.state_dict(), staged / checkpoint)
            copyfile(manifest, staged / "manifest.json")
            copyfile(manifest.with_name("ids.txt"), staged / "ids.txt")
            (staged / "training.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            staged.rename(output_folder)
        for name in ("manifest.json", "ids.txt", "training.json"):
            mlflow.log_artifact(str(output_folder / name))
    typer.echo(f"Saved UniRef50 checkpoint to {output_folder / checkpoint}")


@app.command()
def generate(
    run_folder: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    count: Annotated[int, typer.Option(min=1)] = 500,
    max_length: Annotated[int | None, typer.Option(min=1, help="Sampling length limit in residues.")] = None,
    seed: Annotated[int, typer.Option(min=0)] = 1,
    max_events: Annotated[int, typer.Option(min=1)] = 4096,
    device: Device = Device.cuda,
) -> None:
    """Reload a pilot checkpoint and write a FASTA from seeded random noise."""
    import torch  # ty: ignore[unresolved-import]
    from transformers import AutoTokenizer  # ty: ignore[unresolved-import]

    from editjumps.core.edit_flows.inference import RateField, gillespie_trace
    from editjumps.core.edit_flows.model import EvoFlowsModel
    from editjumps.pipeline.train.uniref50_data import UniformSequencePrior, protein_token_ids

    _check_device(device)
    generation_folder = run_folder / "generation"
    if generation_folder.exists():
        raise typer.BadParameter(f"generation already exists at {generation_folder}", param_hint="--run-folder")
    settings = json.loads((run_folder / "training.json").read_text(encoding="utf-8"))
    if "source_length_counts" in settings:
        counts = {int(length): count for length, count in settings["source_length_counts"].items()}
        supported_cap = settings["max_intermediate_length"]
    else:
        # Older smoke checkpoints used a fixed-length prior.
        counts = {settings["noise_length"]: 1}
        supported_cap = settings["max_length"]
    sampling_cap = supported_cap if max_length is None else max_length
    longest_source = max(counts)
    if not longest_source <= sampling_cap <= supported_cap:
        raise typer.BadParameter(
            f"the sampling limit must be between {longest_source} and {supported_cap} residues",
            param_hint="--max-length",
        )
    prior = UniformSequencePrior(counts)
    tokenizer = AutoTokenizer.from_pretrained(run_folder / "encoder")
    if tokenizer is None:
        raise RuntimeError(f"could not load the tokenizer from {run_folder / 'encoder'}")
    bos_token_id, protein_tokens = protein_token_ids(tokenizer)
    residues = tuple(protein_tokens)
    bos = len(residues)
    alphabet = tuple(range(bos))
    model_ids = torch.tensor([*protein_tokens.values(), bos_token_id], device=device.value)
    checkpoint = settings.get("checkpoint", "evoflows_model.pt")
    model = EvoFlowsModel.load_trained(
        run_folder, rate_head=settings["rate_head"], q_head=settings["q_head"], checkpoint_name=checkpoint,
    ).to(device.value).eval()
    rng = random.Random(seed)
    evaluations = 0

    def rates(x: list[int], t: float) -> RateField:
        nonlocal evaluations
        evaluations += 1
        ins, iq, delete, sub, sq = model(model_ids[x], t)
        # Restrict the CTMC to standard amino acids. Keep each event's original rate
        # by scaling its head by the mass of its allowed tokens before renormalizing.
        iq = iq.index_select(1, model_ids[:bos])
        sq = sq.index_select(1, model_ids[:bos])
        im, sm = iq.sum(dim=1), sq.sum(dim=1)
        return (
            (ins * im).tolist(), (iq / im[:, None].clamp_min(1e-30)).tolist(), delete.tolist(),
            (sub * sm).tolist(), (sq / sm[:, None].clamp_min(1e-30)).tolist(),
        )

    sequences: list[str] = []
    with torch.inference_mode():
        for attempt in range(1, count * 10 + 1):
            x0 = [bos, *prior.sample(alphabet, rng)]
            evaluations = 0
            result, _ = gillespie_trace(x0, rates, rng, max_events=max_events, max_len=sampling_cap + 1)
            if evaluations < max_events and len(result) > 1:
                sequences.append("".join(residues[token] for token in result[1:]))
            if len(sequences) == count:
                break
    if len(sequences) != count:
        raise RuntimeError(f"generated only {len(sequences)} of {count} sequences in {attempt} attempts")

    with TemporaryDirectory(dir=run_folder) as tmp:
        staged = Path(tmp) / "generation"
        staged.mkdir()
        with (staged / "generated.fasta").open("w", encoding="ascii") as handle:
            for i, sequence in enumerate(sequences, 1):
                handle.write(f">uniref50_edit_flows_{i:04d}\n{sequence}\n")
        (staged / "generation.json").write_text(json.dumps({
            "mlflow_run_id": settings["mlflow_run_id"], "checkpoint": f"../{checkpoint}",
            "sampler": "gillespie", "max_events": max_events, "attempts": attempt,
            "count": count, "max_length": sampling_cap, "max_intermediate_length": sampling_cap,
            "seed": seed, "device": device.value, "source_prior": settings["source_prior"],
            "source_length_counts": prior.length_counts,
        }, indent=2) + "\n", encoding="utf-8")
        staged.rename(generation_folder)
    typer.echo(f"Wrote {count} sequences to {generation_folder / 'generated.fasta'}")


if __name__ == "__main__":
    app()
