"""Check rank-zero request dispatch without requiring a device plugin."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import ocdde
from ocdde import __main__ as cli
from ocdde import parallel
from ocdde.parallel import _Coordinator
from ocdde.sampling import _frames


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
        ("A", {"seed": 7, "spread": "idp", "sample_index": 0}),
        ("B", {"seed": 8, "sample_index": 0}),
        ("A", {"seed": 7, "spread": "idp", "sample_index": 1}),
    ]
    assert backend.predict.call_count == 3


@pytest.mark.parametrize("master", [True, False])
def test_parallel_cli_only_coordinator_reads_and_writes(master, model, monkeypatch, capsys):
    factory = Mock(return_value=nullcontext(model if master else None))
    monkeypatch.setattr(parallel, "parallel_sampler", factory)
    fields = Mock(return_value={"seq": "GAG"})
    monkeypatch.setattr(cli, "_fields", fields)
    cli.main(
        [
            "predict",
            "flexibility",
            "-",
            "--device",
            "flagos",
            "--sp-size",
            "2",
            "--num-samples",
            "2",
            "--no-compile",
            "--include-metadata",
            "--a3m",
            "query.a3m",
        ]
    )
    factory.assert_called_once_with(None, device="flagos", sp_size=2, compile=False)
    output = capsys.readouterr().out
    if master:
        fields.assert_called_once()
        result = json.loads(output)
        assert result["site"] == "CA"
        assert result["run_metadata"]["requests"][0]["uses_a3m"]
    else:
        fields.assert_not_called()
        assert output == ""


def test_coordinated_frames_preserve_grid_and_replay_settings(model):
    def predict(target, *, sample_index, **kwargs):
        frame = next(model.sample(target, num_samples=1, **kwargs))
        frame.sample_index = sample_index
        frame.request_seed = kwargs["seed"]
        frame.sampling_options = kwargs["options"]
        frame.sp_size = 2
        return frame

    backend = SimpleNamespace(sp_size=2, is_master=True, predict=predict)
    requests = []
    sampler = _Coordinator(backend, requests.append)
    frames = list(_frames("GAG", model=sampler, num_samples=2, chunk_size=8))
    assert [request["sample_index"] for _, request in requests] == [0, 1]
    assert [frame.metadata["sample_index"] for frame in frames] == [0, 1]
    for frame in frames:
        assert frame.metadata["sp_size"] == 2
        assert frame.metadata["replay_complete"]
        assert frame.metadata["sampling_options"]["chunk_size"] == 8

    engine = ocdde.DDE(model=sampler, num_samples=2, chunk_size=8)
    info = engine.predict("flexibility", seq="GAG", include_metadata=True)["run_metadata"]
    assert info["compile"] is False
    assert info["requests"][0]["sp_size"] == 2


def test_coordinator_rejects_wrong_grid_and_unsupported_options(model):
    backend = Mock(sp_size=2, is_master=True)
    requests = []
    sampler = _Coordinator(backend, requests.append)
    with pytest.raises(ValueError, match="online_qkv"):
        ocdde.sample("GAG", model=sampler, num_samples=1, chunk_size=8, online_qkv=True)
    assert requests == []
    backend.predict.return_value = SimpleNamespace(sp_size=1)
    with pytest.raises(ValueError, match="sp_size=2"):
        ocdde.sample("GAG", model=sampler, num_samples=1)


def test_invalid_grid():
    with pytest.raises(ValueError, match="sp_size"), ocdde.parallel_sampler(sp_size=0):
        pytest.fail("invalid grid")


def test_grid_requires_four_processes(monkeypatch):
    pytest.importorskip("torch.distributed")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with (
        pytest.raises(ValueError, match="nproc-per-node=4"),
        ocdde.parallel_sampler("weights.pt", sp_size=2),
    ):
        pytest.fail("expected a torchrun launch")


def test_parallel_loader_uses_shared_checkpoint_and_stops_workers(sampler_api, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    broadcast = Mock()
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    monkeypatch.delenv("OCDDE_CHECKPOINT", raising=False)
    monkeypatch.setenv("OC2_CHECKPOINT", "shared.pt")
    sampler_api.load_model = Mock(return_value=SimpleNamespace(is_master=True, sp_size=2))
    with ocdde.parallel_sampler(device="cpu") as sampler:
        assert sampler.sp_size == 2
    # OC2 resolves OC2_CHECKPOINT when no DDE-specific path is supplied.
    sampler_api.load_model.assert_called_once_with(None, device="cpu", compile=False, sp_size=2)
    assert broadcast.call_count == 1
    assert broadcast.call_args.args == ([None],)
