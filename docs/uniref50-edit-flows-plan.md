# UniRef50 Edit Flows pilot

## Milestone

Train an Edit Flows model on a reproducible subset of UniRef50 using a GPU. Use the resulting checkpoint to generate **500 de novo protein sequences** without providing an existing protein as a starting sequence. UniRef50 training records are capped at **256 amino acids**. Generation can grow sequences to **512 amino acids** and writes completed sequences at their full length.

The initial training-set target is **100,000 UniRef50 records**. This is a pilot sizing decision. Record the actual count in the run configuration. Foldability, diversity, and novelty evaluation are deferred.

## Implementation plan

1. **Prepare the dataset.** Pin the UniRef50 release and record the source and checksum. Keep nonempty sequences of at most 256 residues that use the standard amino-acid alphabet. Select records using a deterministic rule based on UniRef IDs, and save the selected IDs, selection rule, and data checksum in a manifest. Rebuilding the subset from the same release and manifest should produce the same records.
2. **Add a standalone UniRef50 trainer.** Train on single protein sequences from a verified manifest. The UniRef50 experiment uses its own model module, optimizer loop, and checkpoint export, with the core Edit Flows loss. [Training script](../editjumps/pipeline/train/uniref50_edit_flows.py) · [Model](../editjumps/core/edit_flows/model.py)
3. **Add a de novo generation entry point.** Load the pilot checkpoint and sample without a user-supplied template. Record the requested sequence count, sampling length limit, and seed in the generation configuration. Export FASTA. The current `edit` command takes an existing sequence, so use a separate entry point for this workflow. [Current editing command](../editjumps/editing.py)
4. **Smoke-test on the GPU, then run the pilot.** Do a short run that reaches a training step, saves a checkpoint, reloads it, and produces valid FASTA records. Use the measured GPU memory and throughput to select the pilot settings. Record the GPU, model configuration, and seeds, then train and generate the 500-record FASTA.

## Completion criteria

- The run has a dataset manifest that identifies the exact training records and UniRef50 release.
- The GPU-trained checkpoint can be reloaded and sampled without an input protein sequence.
- The exported FASTA has exactly 500 records. Each sequence is nonempty, respects the sampling length limit, and uses only standard amino acids.
- The FASTA, checkpoint, and data, training, and generation configurations are stored together or linked from the same run record.

## Prepare the pilot dataset

The pilot uses UniRef50 release `2026_04`. Use the release's compressed FASTA snapshot and keep it with the source metadata. Run the subset builder from the repo root:

```bash
uv run --no-sync python -m editjumps.pipeline.preprocess.pretrain.uniref50 \
  --fasta data/pretrain/uniref50/source/uniref50-2026_04.fasta.gz \
  --release 2026_04 \
  --source-url https://ddbj.nig.ac.jp/public/mirror_database/uniprot/uniref/uniref50/uniref50.fasta.gz \
  --expected-records 41243524 \
  --output-dir data/pretrain/uniref50/pilot-2026_04
```

The builder writes `train.fasta`, `ids.txt`, and `manifest.json`. It scans the entire snapshot and selects the 100,000 eligible records with the smallest SHA-256 hashes of their UniRef IDs, so FASTA record order has no effect on selection. The manifest records the SHA-256 of the source archive and both outputs. To rebuild, use the same source archive and a new output directory. The mirror URL is a moving snapshot. The archive used for this pilot has SHA-256 `ddaae384703787f405e3ef8cad9723eb3ed2757617452cd0a71417c6b369288f`.

## Handoff to a CUDA host

Check out the commit containing this guide on a Linux host with an NVIDIA GPU and a working driver. Run all commands from the repo root. Install [uv](https://docs.astral.sh/uv/) on the destination and create a fresh environment there.

Transfer these two directories separately from Git. Together they are about 145 MiB and are ignored by Git.

| Directory | Required files |
|---|---|
| `data/pretrain/uniref50/pilot-2026_04/` | `train.fasta`, `ids.txt`, and `manifest.json` |
| `data/pretrain/base_checkpoints/esm2_t12_35M_UR50D/` | `config.json`, `model.safetensors`, `tokenizer_config.json`, and `vocab.txt` |

Preserve the relative paths above or pass the new locations with `--manifest` and `--model-name`. The trainer verifies the FASTA and ID checksums against the manifest before loading the model. The raw UniRef50 archive is only needed to rebuild the subset. The CPU smoke checkpoint is only a local workflow check. Start GPU training from the ESM-2 base checkpoint.

### GPU smoke test

Install the locked training dependencies and confirm that PyTorch can use CUDA.

```bash
uv sync --locked --python 3.14 --group train
nvidia-smi
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

mkdir -p data/pretrain/uniref50/runs
export MLFLOW_TRACKING_URI=sqlite:///data/pretrain/uniref50/runs/mlflow.db

uv run --no-sync python -m editjumps.pipeline.train.uniref50_edit_flows train \
  --manifest data/pretrain/uniref50/pilot-2026_04/manifest.json \
  --output-folder data/pretrain/uniref50/runs/gpu-smoke \
  --max-steps 10 --batch-size 2 --seed 0

uv run --no-sync python -m editjumps.pipeline.train.uniref50_edit_flows generate \
  --run-folder data/pretrain/uniref50/runs/gpu-smoke \
  --count 3 --seed 1
```

Confirm that the smoke run saved `uniref50_model.pt` and that generation wrote three nonempty FASTA records. Read `peak_cuda_bytes`, `examples_per_second`, and `alignment_seconds` in `gpu-smoke/training.json`. Use the memory measurement to choose the pilot batch size and the throughput to estimate wall time.

### Full pilot

The commands below train for one pass through the training split, rounding up to a full batch. Set `batch_size` from the GPU smoke result. The trainer exports a checkpoint at the end of the run. An interrupted training job must start again, so use a host that can stay up for the estimated runtime. Use fresh run directories for repeat runs.

```bash
batch_size=2
train_records=$(uv run --no-sync python -c 'import json; from pathlib import Path; print(json.loads(Path("data/pretrain/uniref50/runs/gpu-smoke/training.json").read_text())["n_train_sequences"])')
steps=$(( (train_records + batch_size - 1) / batch_size ))

uv run --no-sync python -m editjumps.pipeline.train.uniref50_edit_flows train \
  --manifest data/pretrain/uniref50/pilot-2026_04/manifest.json \
  --output-folder data/pretrain/uniref50/runs/gpu-pilot \
  --max-steps "$steps" --batch-size "$batch_size" --seed 0

uv run --no-sync python -m editjumps.pipeline.train.uniref50_edit_flows generate \
  --run-folder data/pretrain/uniref50/runs/gpu-pilot \
  --count 500 --seed 1
```

Verify that `gpu-pilot/generation/generated.fasta` has 500 nonempty records with only standard amino acids. Keep the whole `gpu-pilot/` directory, which includes the checkpoint, encoder and tokenizer, data manifest and selected IDs, MLflow run ID, training settings, and generation settings. Keep the MLflow SQLite database and its artifact storage if you also want the run history.

## Run settings

The trainer uses the ESM-2 35M trunk and a cubic schedule. For each training example it samples a source length from the training split's length histogram, independently of the target, then samples each source residue uniformly from the 20 standard amino acids. It aligns the two endpoints with global Needleman–Wunsch at unit edit costs. The default 5% validation split keeps identical sequences together. Training visits the remaining records in seeded shuffled passes.

The checkpoint's training record stores the length histogram, which generation uses for its starting sequence. Training and generation can visit states of up to 512 residues, plus a start token. Generation writes completed nonempty sequences at their full length, including records over 256 residues. The optional `--max-length` limits growth during sampling and must accommodate the longest sequence in the starting length distribution.

For a local CPU smoke test, pass `--device cpu` to both commands.
