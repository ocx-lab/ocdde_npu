"""Drive indexed OpenComplex2 inference from one OCDDE process."""

import os
from contextlib import contextmanager

from .sampling import DEFAULT_DEVICE, _check_online_qkv, _compile_flag, _load_model


class _Coordinator:
    def __init__(self, model, broadcast, *, device=DEFAULT_DEVICE, compile=False):
        self.model = model
        self.broadcast = broadcast
        self.device = device
        self.compile = compile

    @property
    def sp_size(self):
        return self.model.sp_size

    @property
    def is_master(self):
        return self.model.is_master

    def sample(self, target, *, num_samples, **settings):
        # Reject unsupported options before dispatch so workers can still receive the stop signal.
        _check_online_qkv(self.device, getattr(settings.get("options"), "online_qkv", False))
        # Dispatch only frames actually consumed, even for interleaved streams.
        for index in range(num_samples):
            request = dict(settings, sample_index=index)
            self.broadcast((target, request))
            yield self.model.predict(target, **request)


@contextmanager
def parallel_sampler(checkpoint=None, *, device=DEFAULT_DEVICE, sp_size=2, compile=None):
    """Enter on every torchrun rank. Only rank zero receives a DDE sampler."""
    if type(sp_size) is not int or sp_size < 2:
        raise ValueError("parallel_sampler requires sp_size >= 2")
    compile = _compile_flag(device, compile)
    import torch
    import torch.distributed as dist

    owned = not dist.is_initialized()
    if owned and int(os.getenv("WORLD_SIZE", "1")) != sp_size**2:
        raise ValueError(f"Use torchrun with --nproc-per-node={sp_size**2} for SP{sp_size}")
    try:
        model = _load_model(checkpoint, device, compile, sp_size=sp_size)
        # Torch-FL routes even CPU subgroup broadcasts through FlagCX.
        # Use the initialized grid's world group on each rank's local device.
        kind = str(device).partition(":")[0]
        local = torch.device(kind)
        if kind != "cpu":
            local = torch.device(kind, torch.accelerator.current_device_index())

        def broadcast(request):
            objects = [request]
            dist.broadcast_object_list(objects, src=0, device=local)
            return objects[0]

        if model.is_master:
            try:
                yield _Coordinator(model, broadcast, device=device, compile=compile)
            finally:
                broadcast(None)
        else:
            while (request := broadcast(None)) is not None:
                target, settings = request
                model.predict(target, **settings)
            yield None
    finally:
        if owned and dist.is_initialized():
            dist.destroy_process_group()
