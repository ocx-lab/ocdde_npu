"""Opt-in run information. Never serialize install URLs, paths or model objects."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


@lru_cache(maxsize=4)
def _installation(package, module_file):
    """Match the imported module to its distribution before attributing a build."""
    if not module_file:
        return None, None
    try:
        dist = distribution(package)
        if not Path(module_file).samefile(dist.locate_file(f"{package}/__init__.py")):
            return None, None
        record = json.loads(dist.read_text("direct_url.json") or "{}")
    except (PackageNotFoundError, OSError, TypeError, ValueError):
        return None, None
    vcs = record.get("vcs_info") if isinstance(record, dict) else None
    if isinstance(vcs, dict) and vcs.get("vcs") == "git":
        commit = vcs.get("commit_id")
        if isinstance(commit, str) and re.fullmatch(r"[a-fA-F0-9]{40}(?:[a-fA-F0-9]{24})?", commit):
            return dist.version, commit.lower()
    return dist.version, None


def _source_digest(name, module_file):
    """Fingerprint package sources even when two local wheels share a version."""
    if not module_file:
        return None
    root = Path(module_file).parent
    if root.name != name:
        return None
    digest = hashlib.sha256()
    try:
        files = sorted(root.glob("*.py"))
        if not files:
            return None
        for path in files:
            digest.update(path.name.encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    except OSError:
        return None
    return digest.hexdigest()


def _build(name, module_file):
    version, commit = _installation(name, module_file)
    return {
        "version": version,
        "commit": commit,
        "source_sha256": _source_digest(name, module_file),
    }


@dataclass
class _Request:
    input_index: int
    condition: str
    requested_seed: int
    spread_schedule: list
    quality: str | None
    uses_a3m: bool
    sp_size: int
    attempted: int = 0
    retained: int = 0
    sample_seed: int | None = None
    sampling_options: dict | None = None
    sampling_options_source: str = "unknown"

    def observe(self, origin, options, passed, seed):
        # Constant space per draw. Never attribute a single setting to mixed frames.
        if self.attempted == 0:
            self.sampling_options_source = origin
            self.sampling_options = options
            self.sample_seed = seed
        else:
            if self.sample_seed != seed:
                self.sample_seed = None
            if self.sampling_options_source != origin or self.sampling_options != options:
                self.sampling_options_source = "mixed"
                self.sampling_options = None
        self.attempted += 1
        self.retained += int(passed)


class RunMetadata:
    """Collect per-request settings for one prediction, including filtered draws."""

    def __init__(self):
        self.requests = []
        self.sampler = None

    def start(self, api, seed, cycle, quality, uses_a3m, sp_size, *, input_index, condition):
        if self.sampler is None:
            self.sampler = _build("opencomplex2", getattr(api, "__file__", None))
        request = _Request(input_index, condition, seed, list(cycle), quality, uses_a3m, sp_size)
        self.requests.append(request)
        return request

    def report(self, task, seed, compile):
        return {
            "task": task,
            "seed": seed,
            "ocdde": _build("ocdde", Path(__file__).with_name("__init__.py")),
            "opencomplex2": self.sampler,
            "compile": compile if self.requests else None,
            "requests": [asdict(request) for request in self.requests],
        }
