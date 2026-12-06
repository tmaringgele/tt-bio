# nanoPLM embeddings with a local checkpoint

This fork adds `tt-bio embed --model nanoplm` for the dense and
mixture-of-experts (MoE) encoders on one Blackhole chip. You supply an
authorized local checkpoint and a separate checkout of the TT-NN backend.
The backend stays in its own repository with its original commits, authors
and pull requests. The checkpoints are private and must be obtained separately.

## Set up the environment

Use the backend's Blackhole runtime in a dedicated Python 3.12 environment.
Its hardware runs used TT-NN 0.81.1, PyTorch 2.5.1+cpu and NumPy 1.26.4.
TT-Bio's standard `tenstorrent` extra selects TT-NN 0.68.0. Keep the
backend's version for these runs. The commands below install this fork from
its root into an environment that already has the TT-Bio host dependencies.
[Package dependencies](../pyproject.toml)

```bash
python -m pip install --no-deps -e .
export NANOPLM_BACKEND=/absolute/path/to/your/backend-checkout
export PYTHONPATH="$NANOPLM_BACKEND${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from importlib.metadata import version; print(version("ttnn"))'
tt-bio embed --help
```

Use a backend revision that includes `tt_nanoplm.ttbio` and, for MoE,
`tt_nanoplm.moe_model`. Keep your checkpoint directories outside both Git
checkouts. Each must contain its matching `model_config.yaml` and
`pytorch_model.bin`. The loader reads both locally.

## Run dense or MoE

Run inside a one-chip Slurm compute step with the scheduler's native device
visibility. Use the backend's per-job compiler-cache setup.
Keep that cache for the measurement series, then verify the saved outputs
before cleaning the temporary job directory. Set `DENSE_CHECKPOINT` and
`MOE_CHECKPOINT` to the corresponding local directories. Choose a new or
empty output directory outside either checkpoint. The commands disable
TT-Bio's Blackhole DRAM-read patch so kernels use the backend's original
TT-Metal headers.

```bash
TT_BIO_BH_DRAM_READ_SPLIT=0 tt-bio embed proteins.fasta --model nanoplm --variant dense \
  --checkpoint "$DENSE_CHECKPOINT" --batch_size 1 --out_dir dense_embeddings

TT_BIO_BH_DRAM_READ_SPLIT=0 tt-bio embed proteins.fasta --model nanoplm --variant moe \
  --checkpoint "$MOE_CHECKPOINT" --batch_size 1 --out_dir moe_embeddings
```

Dense is the default variant and uses BF16 projections. MoE uses FP32
non-expert projections and BF16 expert weights. Both use nanoPLM's tokenizer.
The default NPZ output contains a float32 `per_residue` array with one row per
input residue and a float32 `pooled` vector, the mean of those rows. Padding
and special tokens are excluded. Use `--format parquet` for one pooled
vector per sequence. Each output directory includes a `manifest.json`.

## What remains before an upstream release

The backend has separate Blackhole regression results for dense and MoE.
To validate this entry point, run both commands with real checkpoints and
compare their per-residue and pooled arrays to the same-checkpoint PyTorch
reference on identical sequences, including mixed-length batches. Record the
software revisions, precisions, checkpoint identity and input fixture used.
For each module, the porting guide calls for a Pearson correlation above 0.98
and a relative L2 bound. Measure capacity and warmed throughput on the target board.
[Porting guide](porting-a-model.md) · [Bring-up checklist](model-bringup-checklist.md)

Upstream inclusion requires publicly downloadable weights with clear usage
terms and a comparison with ESMC on several standard embedding benchmarks.
For example, the models can be compared on secondary-structure prediction
and contact prediction using the same datasets, splits, readouts and metrics.
These task scores answer a different question from the device-to-PyTorch
comparison for each nanoPLM checkpoint. [ESMC embedding parity](esmc-embeddings-parity.md)
