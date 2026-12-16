# nanoPLM embeddings

Use `tt-bio embed --model nanoplm` to get one vector per amino acid and a
mean vector for each sequence. Choose the dense encoder or the mixture-of-experts
(MoE) encoder. Both require a separate nanoPLM TT-NN backend and an authorized
local copy of the matching private checkpoint.

## Set up the environment

Use a dedicated Python 3.12 environment with the backend's TT-NN 0.81.1 runtime
and [TT-Bio's host dependencies](../pyproject.toml). The standard
`tenstorrent` extra pins a different TT-NN version. From the TT-Bio source
directory, install the CLI into this environment with the existing dependencies.

```bash
python -m pip install --no-deps -e .
```

Run the following steps in a dedicated shell on a Slurm compute node with one
allocated Blackhole chip (`--gres=gpu:1`). Activate the environment and use
the device visibility set by Slurm. Point `NANOPLM_BACKEND` at the root of
your authorized backend checkout. It must include `scripts/runtime`,
`tt_nanoplm/ttbio.py` and, for MoE, `tt_nanoplm/moe_model.py`.

Set these variables once in the nanoPLM shell. The last export keeps the
backend's original TT-Metal headers for this session.

```bash
export NANOPLM_BACKEND=/path/to/nanoplm_backend
export PYTHONPATH="$NANOPLM_BACKEND${PYTHONPATH:+:$PYTHONPATH}"
export TT_BIO_BH_DRAM_READ_SPLIT=0
tt-bio embed --help
```

## Embed a FASTA file

Use your own `proteins.fasta` or create a short example in a fresh working
directory.

```bash
printf '>example\nACDEFGHIK\n' > proteins.fasta
```

Run the command for your checkpoint. Replace the sample path with a directory
containing `model_config.yaml` and `pytorch_model.bin`. Keep checkpoints outside
the source trees and choose a new or empty output directory outside the
checkpoint directory.

```bash
tt-bio embed proteins.fasta --model nanoplm --variant dense \
  --checkpoint /path/to/dense_checkpoint --out_dir dense_embeddings

tt-bio embed proteins.fasta --model nanoplm --variant moe \
  --checkpoint /path/to/moe_checkpoint --out_dir moe_embeddings
```

The default variant is `dense` and the default batch size is one sequence.
Dense uses BF16 projections. MoE uses FP32 projections outside the experts
and BF16 expert weights.

## Read the embeddings

The output directory contains `manifest.json` and an NPZ file for each FASTA
ID. For the example above, open `dense_embeddings/example.npz` or use
`moe_embeddings/example.npz` for MoE.

```python
import numpy as np

with np.load("dense_embeddings/example.npz") as embedding:
    print(embedding["per_residue"].shape)  # (9, embedding width)
    print(embedding["pooled"].shape)       # (embedding width,)
```

Both arrays use float32. Each row of `per_residue` corresponds to one input
residue in sequence order. The `pooled` vector is the mean of those rows,
excluding special tokens and padding. For one pooled vector per sequence,
add `--format parquet` to write `embeddings.parquet`.

Both CLI variants have been tested on CPU with synthetic weights. Validation
of the CLI with the private checkpoints on Blackhole is pending.
