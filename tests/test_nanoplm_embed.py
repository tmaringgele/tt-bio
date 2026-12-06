"""CPU checks for selecting a local nanoPLM backend and writing TT-Bio embeddings."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from click.testing import CliRunner

from tt_bio import main


@pytest.mark.parametrize(("variant", "precision", "out_format"), [
    ("dense", "bf16", "npz"), ("moe", "fp32", "npz"), ("moe", "fp32", "parquet"),
])
def test_embed_from_local_checkpoint(tmp_path, monkeypatch, variant, precision, out_format):
    from tt_bio import nanoplm

    if out_format == "parquet":
        pq = pytest.importorskip("pyarrow.parquet")
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    fasta = tmp_path / "proteins.fa"
    fasta.write_text(">short\nC\n>long\nACD\n")
    out = tmp_path / "out"
    embeddings = []
    for identifier, sequence in (("short", "C"), ("long", "ACD")):
        rows = np.arange(len(sequence) * 2, dtype=np.float32).reshape(-1, 2)
        embeddings.append(SimpleNamespace(id=identifier, sequence=sequence,
                                          per_residue=rows, pooled=rows.mean(0), logits=None))
    backend = Mock(return_value=embeddings)
    monkeypatch.setattr(nanoplm, "embed", backend)
    options = ["--variant", variant, "--batch_size", "2"] if variant == "moe" else []
    result = CliRunner().invoke(main.cli, [
        "embed", str(fasta), "--model", "nanoplm", "--checkpoint", str(checkpoint),
        "--out_dir", str(out), "--format", out_format, *options,
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    assert backend.call_args.kwargs["variant"] == variant
    assert backend.call_args.kwargs["checkpoint"] == checkpoint
    assert backend.call_args.kwargs["batch_size"] == (2 if variant == "moe" else 1)
    assert list(backend.call_args.args[0].items()) == [("short", "C"), ("long", "ACD")]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["model"] == "nanoplm" and manifest["variant"] == variant
    assert manifest["precision"] == precision
    assert manifest["format"] == out_format
    assert manifest["pool"] == "mean" and manifest["logits"] is False
    assert str(checkpoint) not in json.dumps(manifest)
    assert [row["id"] for row in manifest["sequences"]] == ["short", "long"]
    if out_format == "parquet":
        assert {row["file"] for row in manifest["sequences"]} == {"embeddings.parquet"}
        table = pq.read_table(out / "embeddings.parquet").to_pydict()
        assert table["id"] == ["short", "long"]
        assert table["length"] == [1, 3]
        np.testing.assert_array_equal(table["pooled"], [e.pooled for e in embeddings])
        return
    for row, expected in zip(manifest["sequences"], embeddings):
        assert row["length"] == len(expected.sequence)
        with np.load(out / row["file"], allow_pickle=False) as data:
            assert set(data.files) == {"sequence", "per_residue", "pooled"}
            assert data["sequence"].item() == expected.sequence
            np.testing.assert_array_equal(data["per_residue"], expected.per_residue)
            np.testing.assert_array_equal(data["pooled"], expected.pooled)


@pytest.mark.parametrize("unsupported", [
    ["--fast"], ["--logits"], ["--pool", "cls"], ["--devices", "0,1"],
    ["--controller", "http://localhost:9000"], ["--owner", "example"],
])
def test_unsupported_options_fail_before_inference(tmp_path, monkeypatch, unsupported):
    from tt_bio import nanoplm

    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    backend = Mock(side_effect=AssertionError("unexpected inference"))
    monkeypatch.setattr(nanoplm, "embed", backend)
    out = tmp_path / "out"
    result = CliRunner().invoke(main.cli, [
        "embed", "AG", "--model", "nanoplm", "--checkpoint", str(checkpoint),
        "--out_dir", str(out), *unsupported,
    ])
    assert result.exit_code != 0 and unsupported[0] in result.output
    backend.assert_not_called()
    assert not (out / "manifest.json").exists()


def test_checkpoint_is_required_before_inference(tmp_path, monkeypatch):
    from tt_bio import nanoplm

    backend = Mock(side_effect=AssertionError("unexpected inference"))
    monkeypatch.setattr(nanoplm, "embed", backend)
    result = CliRunner().invoke(main.cli, [
        "embed", "AG", "--model", "nanoplm", "--out_dir", str(tmp_path),
    ])
    assert result.exit_code != 0 and "--checkpoint" in result.output
    backend.assert_not_called()


def test_no_local_weights_or_backend_fails_cleanly(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    out = tmp_path / "out"
    args = ["embed", "AG", "--model", "nanoplm", "--checkpoint", str(weights), "--out_dir", str(out)]
    result = CliRunner().invoke(main.cli, args)
    assert result.exit_code == 1 and "Missing model_config.yaml" in result.output
    assert list(weights.iterdir()) == [] and not out.exists()

    (weights / "model_config.yaml").touch()
    (weights / "pytorch_model.bin").touch()
    monkeypatch.setitem(sys.modules, "scripts.runtime.cooperative_signals", None)
    result = CliRunner().invoke(main.cli, args)
    assert result.exit_code == 1 and "PYTHONPATH" in result.output
    assert not out.exists()


def test_writer_failure_preserves_empty_destination(tmp_path, monkeypatch):
    from tt_bio import embedding_io, nanoplm

    weights = tmp_path / "weights"
    weights.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(nanoplm, "embed", Mock(return_value=[object()]))

    def fail_after_one_record(results, stage):
        (stage / "seq0.npz").write_bytes(b"partial output")
        raise OSError("write failed")

    monkeypatch.setattr(embedding_io, "write_npz_many", fail_after_one_record)
    result = CliRunner().invoke(main.cli, [
        "embed", "AG", "--model", "nanoplm", "--checkpoint", str(weights), "--out_dir", str(out),
    ])
    assert result.exit_code == 1 and "write failed" in result.output
    assert list(out.iterdir()) == []
    assert set(tmp_path.iterdir()) == {weights, out}


@pytest.mark.parametrize("target", ["checkpoint", "nonempty", "unsafe_id"])
def test_invalid_output_fails_before_backend(tmp_path, monkeypatch, target):
    from tt_bio import nanoplm

    weights, out = tmp_path / "weights", tmp_path / "out"
    weights.mkdir()
    data = "AG"
    if target == "checkpoint":
        out = weights / "results"
    elif target == "nonempty":
        out.mkdir()
        (out / "previous.txt").write_text("keep")
    else:
        fasta = tmp_path / "input.fa"
        fasta.write_text(">../elsewhere\nAG\n")
        data = str(fasta)
    backend = Mock(side_effect=AssertionError("unexpected inference"))
    monkeypatch.setattr(nanoplm, "embed", backend)
    result = CliRunner().invoke(main.cli, [
        "embed", data, "--model", "nanoplm", "--checkpoint", str(weights), "--out_dir", str(out),
    ])
    assert result.exit_code == 1 and ("--out_dir" in result.output or "Sequence ID" in result.output)
    backend.assert_not_called()
    if target == "nonempty":
        assert (out / "previous.txt").read_text() == "keep"
    assert not (tmp_path / "elsewhere.npz").exists()
