"""Worker extension that gives vLLM Neuron's worker SkyRL's delta weight sync.

vLLM's GPU worker implements the weight-transfer control plane
(``init_weight_transfer_engine``, ``start_weight_update``, ``update_weights``,
``finish_weight_update``) and SkyRL's ``NewInferenceWorkerWrap`` adds
``fetch_weights`` on top of it. vLLM Neuron's worker has neither, and its
models load a Hugging Face checkpoint only once, into a model built on the
meta device.

This extension implements the same five calls for the ``delta`` backend. The
delta store keeps the current full checkpoint under ``<local_checkpoint_dir>/
weights``. Each update loads that checkpoint into a host-side model of the
same class and copies every tensor into the live model's storage, which keeps
the compiled Neuron graphs valid.

Use it with ``--worker-extension-cls
skyrl.backends.skyrl_train.inference_servers.neuron_worker_wrap.NeuronInferenceWorkerWrap``
and ``--weight-transfer-config '{"backend": "delta"}'``.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger

logger = init_logger(__name__)


class NeuronInferenceWorkerWrap:
    """Mixed into vLLM Neuron's worker by ``--worker-extension-cls``."""

    _skyrl_store = None
    _skyrl_target_version = None

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        from skyrl.backends.skyrl_train.weight_sync.delta.checkpoint import LocalCheckpointStore
        from skyrl.backends.skyrl_train.weight_sync.delta.engine import DeltaTransferInitInfo

        allowed = set(DeltaTransferInitInfo.__dataclass_fields__)
        info = DeltaTransferInitInfo(**{k: v for k, v in init_info.items() if k in allowed})
        self._skyrl_store = LocalCheckpointStore(
            base_model_path=info.base_model_path,
            local_checkpoint_dir=info.local_checkpoint_dir,
            cloud_download_workers=info.cloud_download_workers,
        )
        logger.info("Initialized Neuron delta weight sync at %s", info.local_checkpoint_dir)

    def fetch_weights(self, target_version: int, sync_dir: str | None = None, uri: str | None = None):
        store = self._require_store()
        t0 = time.perf_counter()
        stats = store.fetch(target_version=target_version, sync_dir=sync_dir, uri=uri)
        return {"status": "ok", "target_version": target_version, "stats": {**stats, "total_s": time.perf_counter() - t0}}

    def start_weight_update(self) -> None:
        self._require_store()

    def update_weights(self, update_info: dict | list[dict]) -> None:
        from skyrl.backends.skyrl_train.weight_sync.delta.engine import DeltaTransferUpdateInfo

        if isinstance(update_info, list):
            update_info = update_info[self.rank]
        allowed = set(DeltaTransferUpdateInfo.__dataclass_fields__)
        info = DeltaTransferUpdateInfo(**{k: v for k, v in update_info.items() if k in allowed})
        store = self._require_store()
        target_version = info.resolved_target_version
        store.validate_ready(target_version)
        t0 = time.perf_counter()
        with set_current_vllm_config(self.model_runner.vllm_config):
            copied = self._skyrl_copy_checkpoint_into_model(str(store._current_checkpoint_dir()))
        logger.info(
            "Neuron delta reload: target_version=%s copied=%d tensors in %.3f s",
            target_version,
            copied,
            time.perf_counter() - t0,
        )

    def finish_weight_update(self) -> None:
        pass

    def _require_store(self):
        if self._skyrl_store is None:
            raise RuntimeError("init_weight_transfer_engine has not been called")
        return self._skyrl_store

    def _skyrl_copy_checkpoint_into_model(self, checkpoint_dir: str) -> int:
        runner = self.model_runner
        live = getattr(runner.model, "_orig_mod", runner.model)
        with torch.device("meta"):
            fresh = type(live).from_configs(runner.vllm_config.model_config.hf_config, runner.neuron_config)
        fresh.load_weights(checkpoint_dir, torch.device("cpu"), runner.vllm_config.load_config.download_dir)
        live_state = live.state_dict()
        copied = 0
        with torch.no_grad():
            for name, tensor in fresh.state_dict().items():
                target: Any = live_state.get(name)
                if target is not None and tensor.device.type != "meta":
                    target.copy_(tensor.to(target.dtype))
                    copied += 1
        return copied
