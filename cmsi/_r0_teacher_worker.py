"""Record the model files and CUDA graphs the teacher worker loads."""
from inspect import signature
import os
from pathlib import Path

from vllm.model_executor.model_loader import default_loader
from vllm.v1.worker.gpu_worker import Worker

from cmsi._r0_runtime import _replace_attr


class ObservedWorker(Worker):
    def load_model(self):
        observations = []
        indexes = {}
        prepare = default_loader.DefaultModelLoader._prepare_weights
        prepare_signature = signature(prepare)
        filter_files = default_loader.filter_duplicate_safetensors_files

        def track_index(files, folder, name):
            selected = filter_files(files, folder, name)
            if (Path(folder) / name).is_file():
                indexes[Path(folder)] = name
            return selected

        def track_weights(loader, *args, **kwargs):
            arguments = prepare_signature.bind(loader, *args, **kwargs).arguments
            result = prepare(loader, *args, **kwargs)
            folder, files, _ = result
            observations.append((arguments["model_name_or_path"], arguments["revision"], folder, files))
            return result

        with (_replace_attr(default_loader.DefaultModelLoader, "_prepare_weights", track_weights),
              _replace_attr(default_loader, "filter_duplicate_safetensors_files", track_index)):
            super().load_model()
        # The Hub can supply a str subclass that vLLM RPC cannot serialize.
        self._r0_weights = [(repo, str(rev), str(folder), list(files), indexes.get(Path(folder)))
                            for repo, rev, folder, files in observations]

    def compile_or_warm_up_model(self):
        runner = self.model_runner
        sizes = set()

        if self.use_v2_model_runner:
            from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

            capture = CudaGraphManager.capture

            def observe_v2(manager, create_forward_fn, *args, **kwargs):
                def observe_forward(descriptor, **options):
                    forward = create_forward_fn(descriptor, **options)
                    sizes.add(descriptor.num_tokens)
                    return forward

                return capture(manager, observe_forward, *args, **kwargs)

            with _replace_attr(CudaGraphManager, "capture", observe_v2):
                compilation_times = super().compile_or_warm_up_model()
        else:
            capture = runner._capture_cudagraphs

            def observe(batch_descriptors, *args, **kwargs):
                result = capture(batch_descriptors, *args, **kwargs)
                sizes.update(descriptor.num_tokens for descriptor in batch_descriptors)
                return result

            runner._capture_cudagraphs = observe
            try:
                compilation_times = super().compile_or_warm_up_model()
            finally:
                del runner._capture_cudagraphs
        self._r0_graphs = runner.compilation_config.cudagraph_mode.name, sorted(sizes)
        return compilation_times

    def r0_observations(self):
        return os.getpid(), self._r0_weights, self._r0_graphs
