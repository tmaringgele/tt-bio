"""Run an externally supplied nanoPLM encoder on one allocated Tenstorrent chip."""

import os
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from tt_bio import embedding_io

PRECISIONS = {"dense": "bf16", "moe": "fp32"}


def embed(sequences, *, checkpoint: Path, variant: str, batch_size: int):
    """Return aligned residue and mean embeddings using the local encoder port."""
    if variant not in PRECISIONS:
        raise ValueError(f"Unknown nanoPLM variant {variant!r}")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("--batch_size must be positive")
    checkpoint = Path(checkpoint)
    for filename in ("model_config.yaml", "pytorch_model.bin"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"Missing {filename} in --checkpoint directory")

    try:
        from scripts.runtime.cooperative_signals import cooperative_signals
        from scripts.runtime.slurm_job import open_job_device, slurm_job
        from tt_nanoplm.tokenizer import ProteinTokenizer
        from tt_nanoplm.ttbio import embed_sequences

        if variant == "dense":
            from tt_nanoplm.model import TTDenseEncoder as Encoder
            from tt_nanoplm.weights import load_checkpoint
        else:
            from tt_nanoplm.moe_model import TTMoEEncoder as Encoder
            from tt_nanoplm.moe_model import load_moe_checkpoint as load_checkpoint
    except ImportError as error:
        raise ImportError(
            f"Cannot import the local nanoPLM {variant} backend ({error}). "
            "Add its checkout root to PYTHONPATH in the nanoPLM environment."
        ) from error

    # TT-NN reads visibility on import. The port verifies that the native Slurm
    # allocation matches it, then checks the PCIe device count before opening.
    slurm_job(require_scope=True)
    if os.environ.get("TT_BIO_METAL_OVERLAY"):
        raise ValueError("Use the nanoPLM runtime without a TT-Bio kernel overlay. "
                         "Start a fresh process with TT_BIO_BH_DRAM_READ_SPLIT=0.")
    try:
        runtime = version("ttnn")
    except PackageNotFoundError as error:
        raise ImportError("Activate the nanoPLM runtime with ttnn 0.81.1") from error
    if runtime.split("+", 1)[0] != "0.81.1":
        raise ValueError(f"nanoPLM uses ttnn 0.81.1; found {runtime}. Activate the nanoPLM runtime.")

    config, state = load_checkpoint(checkpoint)
    trunk = config if variant == "dense" else config.encoder
    tokenizer = ProteinTokenizer(num_register_tokens=trunk.num_register_tokens)
    for identifier, sequence in sequences.items():
        if len(tokenizer.encode(sequence)) > trunk.max_position_embeddings:
            raise ValueError(f"Protein {identifier!r} exceeds the encoder's token limit")

    import ttnn

    with cooperative_signals(), ExitStack() as cleanup:
        device = open_job_device(0)
        cleanup.callback(ttnn.close_device, device)
        if device.arch() != ttnn.Arch.BLACKHOLE:
            raise ValueError("nanoPLM requires a Blackhole device")
        model = Encoder(config, state, device, precision=PRECISIONS[variant])
        cleanup.callback(model.close)
        del state
        return embed_sequences(model, sequences, batch_size=batch_size)


def _validate_output(out: Path, checkpoint: Path, sequences, out_format: str) -> None:
    if out.resolve().is_relative_to(checkpoint.resolve()):
        raise ValueError("--out_dir must be outside the checkpoint directory")
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("--out_dir must be a new or empty directory")
    if out_format == "npz":
        for identifier in sequences:
            if (not identifier or identifier in {".", ".."} or Path(identifier).name != identifier
                    or "\\" in identifier or "\x00" in identifier):
                raise ValueError(f"Sequence ID {identifier!r} must be a single filename for NPZ output")


def run(data, *, checkpoint: Path, variant: str, batch_size: int, out: Path, out_format: str):
    """Publish a complete embedding directory, including its manifest, in one rename."""
    sequences = embedding_io.load_sequences(data)
    _validate_output(out, checkpoint, sequences, out_format)
    results = embed(sequences, checkpoint=checkpoint, variant=variant, batch_size=batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        if out_format == "npz":
            embedding_io.write_npz_many(results, stage)
        else:
            embedding_io.write_parquet(results, stage / "embeddings.parquet")
        embedding_io.write_manifest(results, stage / "manifest.json", model="nanoplm", pool="mean",
                                    fast=False, out_format=out_format, return_logits=False,
                                    variant=variant, precision=PRECISIONS[variant])
        stage.replace(out)
    return len(results), results[0].pooled.shape[0]
