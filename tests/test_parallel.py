"""Check rank-zero request dispatch without requiring a device plugin."""

import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

import ocdde
from ocdde import __main__ as cli
from ocdde.parallel import _Coordinator


def test_indexed_requests_follow_consumption():
    requests = []
    backend = Mock()
    backend.predict.side_effect = ["first", "second", "third"]
    sampler = _Coordinator(backend, requests.append)
    stream = sampler.sample("A", num_samples=5, seed=7, spread="idp")
    assert next(stream) == "first"
    assert list(sampler.sample("B", num_samples=1, seed=8)) == ["second"]
    assert next(stream) == "third"
    stream.close()
    assert requests == [
        ("A", dict(seed=7, spread="idp", sample_index=0)),
        ("B", dict(seed=8, sample_index=0)),
        ("A", dict(seed=7, spread="idp", sample_index=1)),
    ]
    assert backend.predict.call_count == 3


@pytest.mark.parametrize("master", [True, False])
def test_parallel_cli_only_coordinator_reads_and_writes(master, model, monkeypatch, capsys):
    factory = Mock(return_value=nullcontext(model if master else None))
    monkeypatch.setattr(cli, "parallel_sampler", factory)
    fields = Mock(return_value={"seq": "GAG"})
    monkeypatch.setattr(cli, "_fields", fields)
    cli.main(
        ["predict", "flexibility", "-", "--device", "flagos", "--sp-size", "2", "--num-samples", "2"]
    )
    factory.assert_called_once_with(None, device="flagos", sp_size=2)
    output = capsys.readouterr().out
    if master:
        fields.assert_called_once()
        assert json.loads(output)["site"] == "CA"
    else:
        fields.assert_not_called()
        assert output == ""


def test_invalid_grid():
    with pytest.raises(ValueError, match="sp_size"):
        with ocdde.parallel_sampler(sp_size=0):
            pytest.fail("invalid grid")


def test_grid_requires_four_processes(monkeypatch):
    pytest.importorskip("torch.distributed")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(ValueError, match="nproc-per-node=4"):
        with ocdde.parallel_sampler("weights.pt", sp_size=2):
            pytest.fail("expected a torchrun launch")
