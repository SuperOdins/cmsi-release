"""Fingerprint of the teacher inference engine."""
from contextlib import nullcontext
from enum import Enum
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys


_FIELD_TYPES = {
    "scheduler_config.max_num_seqs": int,
    "scheduler_config.max_num_batched_tokens": int,
    "scheduler_config.enable_chunked_prefill": bool,
    "scheduler_config.async_scheduling": bool,
    "scheduler_config.policy": str,
    "cache_config.block_size": int,
    "cache_config.gpu_memory_utilization": float,
    "cache_config.enable_prefix_caching": bool,
    "cache_config.num_gpu_blocks_override": int,
    "cache_config.num_gpu_blocks": int,
    "model_config.model": str,
    "model_config.tokenizer": str,
    "model_config.revision": str,
    "model_config.tokenizer_revision": str,
    "model_config.dtype": "torch.dtype",
    "model_config.max_model_len": int,
    "model_config.generation_config": str,
    "model_config.enforce_eager": bool,
    "compilation_config.cudagraph_mode": Enum,
    "compilation_config.cudagraph_num_of_warmups": int,
    "compilation_config.cudagraph_copy_inputs": bool,
    "compilation_config.cudagraph_specialize_lora": bool,
    "compilation_config.max_cudagraph_capture_size": int,
    "compilation_config.cudagraph_capture_sizes": list,
    "parallel_config.tensor_parallel_size": int,
}
ENGINE_FIELDS_V1: tuple = tuple(_FIELD_TYPES)

_MISSING = object()
_LOGGING_ENV = {"VLLM_LOGGING_LEVEL", "VLLM_CONFIGURE_LOGGING"}
_OTHER_TEACHER_ENV = {"CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF"}
# The teacher stack may use a versioned or wheel-renamed CUDA runtime.
_CUDART_FILENAME = re.compile(r"libcudart(?:-[^/]+)?\.so(?:\.\d+)*")


def resolved(llm) -> tuple:
    """Return the complete JSON payload and its canonical SHA-256."""
    raw = {
        path: _required(llm, "llm_engine.vllm_config." + path)
        for path in ENGINE_FIELDS_V1
    }
    fields = {path: _json_field(path, value) for path, value in raw.items()}
    payload = {
        "fields": fields,
        "env": _teacher_env(os.environ),
        "versions": _versions(),
        "converter": _converter_identity(),
    }
    model, tokenizer = _loader_observations(llm)
    payload["model_files"] = _snapshot_files(
        fields["model_config.model"], fields["model_config.revision"], model
    )
    payload["tokenizer_files"] = _snapshot_files(
        fields["model_config.tokenizer"], fields["model_config.tokenizer_revision"], tokenizer
    )
    payload["gpu"] = _gpu_identity(llm)
    return payload, _canonical_sha256(payload)


def _required(obj, path):
    names = path.split(".")
    for i, name in enumerate(names):
        obj = getattr(obj, name, _MISSING)
        if obj is _MISSING or obj is None:
            print("Missing resolved engine field: " + ".".join(names[: i + 1]), file=sys.stderr)
            raise SystemExit("ENGINE_FIELD_MISSING")
    return obj


def _json_field(path, value):
    expected = _FIELD_TYPES[path]
    if expected == "torch.dtype":
        import torch

        for dtype, label in (
            (torch.bfloat16, "bfloat16"),
            (torch.float16, "float16"),
            (torch.float32, "float32"),
        ):
            if value is dtype:
                return label
        raise TypeError(f"{path}: unsupported dtype")
    if expected is Enum and isinstance(value, Enum):
        return value.name
    if expected is str and isinstance(value, str):
        return str(value)  # vLLM 0.30 stores revisions as ResolvedRevision, a str subclass
    if type(value) is not expected:
        raise TypeError(f"{path}: expected {expected.__name__}")
    if expected is list:
        if not all(type(item) is int for item in value):
            raise TypeError(f"{path}: expected integer capture sizes")
        return value.copy()
    return value


def _teacher_env(environ):
    return {
        key: value for key, value in environ.items()
        if (key.startswith("VLLM_") or key in _OTHER_TEACHER_ENV)
        and key not in _LOGGING_ENV
    }


def _canonical_sha256(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _versions():
    versions = {}
    for name in ("vllm", "torch", "flashinfer", "triton", "transformers"):
        if name == "flashinfer":
            try:
                version = metadata.version("flashinfer-python")
            except metadata.PackageNotFoundError:
                version = metadata.version("flashinfer")
        else:
            version = metadata.version(name)
        if not version or not version.strip():
            raise ValueError(f"{name}: missing installed version")
        versions[name] = version
    versions["cuda"] = _cuda_runtime_version()
    return versions


def _cuda_runtime_version():
    import ctypes

    version = ctypes.c_int()
    status = _load_cuda_runtime().cudaRuntimeGetVersion(ctypes.byref(version))
    if status:
        raise RuntimeError(f"cudaRuntimeGetVersion failed with status {status}")
    if version.value < 1000:
        raise ValueError(f"Invalid CUDA runtime version: {version.value}")
    major, remainder = divmod(version.value, 1000)
    return f"{major}.{remainder // 10}"


def _mapped_cuda_runtime(pid):
    libraries = set()
    with Path(f"/proc/{pid}/maps").open(encoding="utf-8") as maps:
        for line in maps:
            columns = line.split(maxsplit=5)
            if len(columns) == 6:
                mapped = columns[5].rstrip("\n")
                path = Path(mapped)
                if path.is_absolute() and _CUDART_FILENAME.fullmatch(path.name):
                    libraries.add(path.resolve(strict=True))
    if len(libraries) != 1:
        raise RuntimeError(f"Expected one mapped libcudart in PID {pid}, found {len(libraries)}")
    return libraries.pop()


def _load_cuda_runtime():
    import ctypes

    runtime = ctypes.CDLL(str(_mapped_cuda_runtime("self")), mode=os.RTLD_NOLOAD)
    runtime.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    runtime.cudaRuntimeGetVersion.restype = ctypes.c_int
    return runtime


def _converter_identity():
    from inspect import getsourcefile

    from cmsi import fz, teacher_vllm

    source = getsourcefile(teacher_vllm)
    if source is None:
        raise FileNotFoundError("Cannot identify the teacher converter source")
    return {
        "blob_sha1": fz._blob_sha1(Path(source)),
        "version": teacher_vllm.CONVERTER_VERSION,
    }


def _loader_observations(llm):
    model, tokenizer = llm._cmsi_loader_observations
    config = llm.llm_engine.vllm_config.model_config
    if (
        (model.repo_id, model.revision) != (config.model, config.revision)
        or (tokenizer.repo_id, tokenizer.revision) != (config.tokenizer, config.tokenizer_revision)
    ):
        raise RuntimeError("Loader observations disagree with the resolved model or tokenizer revision")
    return model, tokenizer


def _lookup_snapshot(repo_id, revision, cache_root, *, local_only):
    from huggingface_hub import snapshot_download

    if local_only is not True or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Snapshot lookup requires an exact local commit revision")
    path = Path(snapshot_download(
        repo_id, revision=revision, cache_dir=cache_root, local_files_only=True
    )).resolve(strict=True)
    if (
        path.name != revision or path.parent.name != "snapshots"
        or path.parent.parent.parent != Path(cache_root).resolve(strict=True)
    ):
        raise RuntimeError(f"Snapshot is outside the observed cache or differs from revision {revision}")
    return path


def _snapshot_files(repo_id, revision, observation):
    root = _lookup_snapshot(repo_id, revision, observation.cache_root, local_only=True).resolve(strict=True)
    blobs = root.parent.parent / "blobs"
    files = dict.fromkeys(observation.files)
    if not files:
        raise ValueError(f"No observed snapshot files for {repo_id}")

    hashes = {}
    if observation.weight_index is not None:
        index_name = observation.weight_index
        name, index_path = _snapshot_file(root, blobs, index_name)
        data = index_path.read_bytes()
        weights = json.loads(data)["weight_map"]
        if not isinstance(weights, dict) or not weights:
            raise ValueError("Weight index requires a nonempty weight_map")
        hashes[name] = hashlib.sha256(data).hexdigest()
        files.update(dict.fromkeys(weights.values()))

    for name in files:
        relative, path = _snapshot_file(root, blobs, name)
        if relative not in hashes:
            with path.open("rb") as file:
                hashes[relative] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def _snapshot_file(root, blobs, name):
    relative = PurePosixPath(name)
    if (
        not relative.parts or relative.is_absolute() or ".." in relative.parts
        or PureWindowsPath(name).drive or "\\" in name
    ):
        raise ValueError(f"Expected a snapshot-relative file name: {name!r}")
    candidate = root / relative
    path = candidate.resolve(strict=True)
    # huggingface_hub 1.3x links the repo blob on to a hub-wide blob store, so check only the first hop.
    hop = Path(os.path.normpath(candidate.parent / os.readlink(candidate))) if candidate.is_symlink() else None
    hf_blob = hop is not None and hop.is_relative_to(blobs)
    if not path.is_relative_to(root) and not hf_blob:
        raise ValueError(f"Snapshot file points outside its repository cache: {name!r}")
    return relative.as_posix(), path


def _worker_pids(llm):
    pids = tuple(llm._cmsi_worker_pids)
    if not pids or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise RuntimeError("No valid GPU worker PIDs were observed for this engine")
    parent = os.getpid()
    out_of_process = set(pids) - {parent}
    if out_of_process:
        runtime = _mapped_cuda_runtime("self")
        if any(_mapped_cuda_runtime(pid) != runtime for pid in out_of_process):
            raise RuntimeError("Teacher parent and worker use different CUDA runtime libraries")
    return pids


def _load_nvml():
    import pynvml

    return _Nvml(pynvml)


class _Nvml:
    def __init__(self, api):
        self.api = api

    def __enter__(self):
        self.api.nvmlInit()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.api.nvmlShutdown()
        except self.api.NVMLError:
            if exc_type is None:
                raise

    def devices(self):
        api = self.api
        handles = []
        for index in range(api.nvmlDeviceGetCount()):
            parent = api.nvmlDeviceGetHandleByIndex(index)
            try:
                current_mig_mode, _ = api.nvmlDeviceGetMigMode(parent)
            except api.NVMLError_NotSupported:
                current_mig_mode = api.NVML_DEVICE_MIG_DISABLE
            if current_mig_mode == api.NVML_DEVICE_MIG_ENABLE:
                for slot in range(api.nvmlDeviceGetMaxMigDeviceCount(parent)):
                    try:
                        instance = api.nvmlDeviceGetMigDeviceHandleByIndex(parent, slot)
                    except api.NVMLError_NotFound:
                        continue
                    handles.append((parent, instance))
            else:
                handles.append((parent, parent))
        return tuple(handles)

    def compute_pids(self, handle):
        _, device = handle
        return tuple(process.pid for process in self.api.nvmlDeviceGetComputeRunningProcesses(device))

    def name(self, handle):
        _, device = handle
        name = self.api.nvmlDeviceGetName(device)
        return name.decode("utf-8") if isinstance(name, bytes) else name

    def memory_total(self, handle):
        parent, device = handle
        api = self.api
        if api.nvmlDeviceGetVirtualizationMode(parent) == api.NVML_GPU_VIRTUALIZATION_MODE_HOST_VGPU:
            raise RuntimeError("NVML cannot identify assigned vGPU memory from the host device handle")
        return api.nvmlDeviceGetMemoryInfo(device).total


def _gpu_identity(llm):
    pids = set(_worker_pids(llm))
    nvml = _load_nvml()
    # Observation providers may manage their own lifetime.
    with nvml if hasattr(type(nvml), "__enter__") else nullcontext(nvml):
        matches = [device for device in nvml.devices() if pids.intersection(nvml.compute_pids(device))]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one NVML device for the teacher workers, found {len(matches)}")
        name = nvml.name(matches[0])
        total = nvml.memory_total(matches[0])
    return {"name": name, "memory_total_bytes": total}
