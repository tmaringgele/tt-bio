"""Host-side input and output shared by the protein embedding models."""

import errno
import os
from pathlib import Path

import numpy as np


def read_fasta(path) -> dict[str, str]:
    """Parse a FASTA file into an ordered {id: sequence} dict (uppercased).

    Colliding record ids are disambiguated with a numeric suffix so no sequence
    is silently dropped.
    """
    seqs: dict[str, str] = {}
    sid, buf = None, []

    def flush():
        if sid is None:
            return
        seq = "".join(buf).upper()
        name = sid
        n = 2
        while name in seqs:
            name = f"{sid}_{n}"
            n += 1
        seqs[name] = seq

    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            sid = line[1:].split()[0] if line[1:].split() else f"seq{len(seqs)}"
            buf = []
        else:
            buf.append(line)
    flush()
    return seqs


def read_yaml(path) -> dict[str, str]:
    """Parse a YAML {id: sequence} mapping into an ordered dict (uppercased)."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(doc, dict) or not doc or not all(isinstance(v, str) for v in doc.values()):
        raise ValueError(f"{path}: expected a YAML mapping of {{id: sequence}}, got {doc!r}")
    return {str(k): "".join(v.split()).upper() for k, v in doc.items()}


def load_sequences(data) -> dict[str, str]:
    """Load {id: sequence} from a path or a bare sequence string.

    ``data`` may be: a FASTA file, a directory of FASTA files (merged, id
    collisions disambiguated), a YAML file (a flat ``{id: sequence}`` mapping),
    or — if it isn't an existing path — a single raw protein sequence (given
    the id ``seq0``).
    """
    path = Path(data).expanduser()
    try:
        is_dir, is_file = path.is_dir(), path.is_file()
    except OSError as error:
        # A bare protein can be longer than a filesystem path component.
        if error.errno != errno.ENAMETOOLONG:
            raise
        is_dir = is_file = False
    if is_dir:
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".fa", ".fasta", ".fas"))
        if not files:
            raise ValueError(f"no FASTA files (.fa/.fasta/.fas) found in {path}")
        seqs: dict[str, str] = {}
        for fp in files:
            for sid, seq in read_fasta(fp).items():
                key, n = sid, 2
                while key in seqs:
                    key, n = f"{sid}_{n}", n + 1
                seqs[key] = seq
    elif is_file:
        suffix = path.suffix.lower()
        if suffix in (".fa", ".fasta", ".fas"):
            seqs = read_fasta(path)
        elif suffix in (".yml", ".yaml"):
            seqs = read_yaml(path)
        else:
            raise ValueError(f"unsupported file type {suffix!r} for {path} "
                             "(use .fasta/.fa/.fas or .yml/.yaml)")
    else:
        seq = str(data).strip()
        if not (seq and seq.replace(" ", "").isalpha()):
            raise ValueError(f"{data!r} is not an existing file/directory, and not a bare "
                             "protein sequence (letters only)")
        seqs = {"seq0": "".join(seq.split()).upper()}
    if not seqs:
        raise ValueError(f"no sequences found in {data}")
    # The tokenizer maps anything it does not know to <unk>, so a digit or a stray symbol in a
    # file would embed as a residue that is not there. The bare-string path already refused it.
    for sid, seq in seqs.items():
        bad = [f"{i + 1}{c}" for i, c in enumerate(seq) if not c.isalpha()]
        if bad:
            raise ValueError(f"sequence {sid!r} has non-letter character(s) at "
                             f"{', '.join(bad[:8])}: a protein sequence is letters only")
    return seqs


def write_npz(emb, path) -> None:
    """Write one sequence's full embeddings to a compressed .npz."""
    arrays = dict(per_residue=emb.per_residue, pooled=emb.pooled,
                  sequence=np.array(emb.sequence))
    if emb.logits is not None:
        arrays["logits"] = emb.logits
    np.savez_compressed(path, **arrays)


def write_npz_many(embeddings, out_dir, max_workers: int | None = None) -> None:
    """Write one npz per embedding, parallel across host threads.

    np.savez_compressed spends its time in zlib's C compress loop, which
    releases the GIL on multi-KB buffers, so threads give a near-linear
    speedup. The serial loop otherwise dominates multicard embed wall-clock:
    measured 83 ms/seq (72 s of an 83 s 864-sequence 4-card run sat in the
    parent's write phase while the shards' device work took ~7 s).
    """
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(32, os.cpu_count() or 8))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda e: write_npz(e, out_dir / f"{e.id}.npz"), embeddings))


def write_parquet(embeddings, path) -> None:
    """Write the pooled embedding matrix (one row per sequence) to Parquet.

    Per-residue embeddings are ragged (per-length), so the tabular artifact
    holds the fixed-size pooled vector; use ``write_npz`` for per-residue output.
    """
    import pandas as pd

    df = pd.DataFrame({
        "id": [e.id for e in embeddings],
        "sequence": [e.sequence for e in embeddings],
        "length": [len(e.sequence) for e in embeddings],
        "pooled": [e.pooled.tolist() for e in embeddings],
    })
    df.to_parquet(path)


# What a run's logits array is, per model family. SaProt's head is the fused AA+3Di
# vocabulary, ESMC's is the 64-token sequence head; the manifest has to say which, and
# saying it here rather than patching the written JSON afterwards is what keeps a run
# that produced no logits from advertising a shape for them.
LOGITS_SHAPE = "[length, 64] float32 (per-residue sequence-head logits)"
SAPROT_LOGITS_SHAPE = ("[length, 446] float32 (per-residue MLM logits over the fused "
                       "AA+3Di vocab)")


def write_manifest(embeddings, path, *, model: str, pool: str,
                   fast: bool, out_format: str, return_logits: bool,
                   logits_shape: str = LOGITS_SHAPE, variant: str | None = None,
                   precision: str | None = None) -> None:
    """Write a manifest.json documenting a run's outputs — shapes, dtype, ordering,
    and which file holds each sequence — so a downstream consumer never has to
    read the code to know what it's looking at.
    """
    id_lengths = [(e.id, len(e.sequence)) for e in embeddings]
    d_model = int(embeddings[0].pooled.shape[0])
    write_manifest_for(id_lengths, d_model, path, model=model, pool=pool, fast=fast,
                       out_format=out_format, return_logits=return_logits,
                       logits_shape=logits_shape, variant=variant, precision=precision)


def write_manifest_for(id_lengths: list[tuple[str, int]], d_model: int, path, *, model: str,
                       pool: str, fast: bool, out_format: str, return_logits: bool,
                       logits_shape: str = LOGITS_SHAPE, variant: str | None = None,
                       precision: str | None = None) -> None:
    """Core of :func:`write_manifest`, taking ``(id, length)`` pairs directly.

    Lets a caller that only has per-sequence id/length (e.g. reassembled from
    several --controller shard results, never materialized as ESMCEmbedding
    objects) still emit the same manifest shape.
    """
    import json

    manifest = {
        "model": model, "pool": pool, "fast": fast, "format": out_format,
        "d_model": d_model, "dtype": "float32", "logits": bool(return_logits),
        "shapes": {
            "per_residue": "[length, d_model] float32, one row per residue, <cls>/<eos> stripped",
            "pooled": "[d_model] float32",
            "logits": logits_shape if return_logits else None,
        },
        "sequences": [
            {"id": sid, "length": length,
             "file": f"{sid}.npz" if out_format == "npz" else "embeddings.parquet"}
            for sid, length in id_lengths
        ],
    }
    if variant is not None:
        manifest["variant"] = variant
        manifest["precision"] = precision
        manifest["shapes"]["per_residue"] = "[length, d_model] float32, one row per residue"
    Path(path).write_text(json.dumps(manifest, indent=2))
