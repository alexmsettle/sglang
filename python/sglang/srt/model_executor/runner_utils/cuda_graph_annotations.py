"""Record which nn.Module produced each kernel node of captured CUDA graphs.

Set SGLANG_CUDA_GRAPH_ANNOTATIONS_PATH to a JSON file path to enable. The file
maps each graph kernel node id to the module FQN that launched it, so a profile
(e.g. nsys with --cuda-graph-trace=node) can be attributed to model layers.

Needs a PyTorch with ``torch.cuda.graph(enable_annotations=...)`` and
``torch.cuda.graph_annotations``. Off by default; when the variable is unset
none of this code touches PyTorch.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

import torch
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def cuda_graph_annotations_path() -> str:
    """Output path for the kernel annotations, or "" when disabled."""
    return envs.SGLANG_CUDA_GRAPH_ANNOTATIONS_PATH.get()


def cuda_graph_annotations_enabled() -> bool:
    path = cuda_graph_annotations_path()
    if not path:
        return False
    if not hasattr(torch.cuda, "graph_annotations"):
        logger.warning(
            "SGLANG_CUDA_GRAPH_ANNOTATIONS_PATH is set but this PyTorch has no "
            "torch.cuda.graph_annotations; CUDA graph annotations are disabled."
        )
        return False
    return True


def graph_capture_kwargs(device_module: Any = torch.cuda) -> Dict[str, Any]:
    """Extra kwargs for ``torch.cuda.graph(...)`` when annotations are on."""
    if device_module is torch.cuda and cuda_graph_annotations_enabled():
        return {"enable_annotations": True}
    return {}


def inductor_annotation_config() -> Dict[str, Any]:
    """Inductor options that name compiled kernels with their module FQN."""
    if cuda_graph_annotations_enabled():
        return {"triton.cudagraph_kernel_annotations": True}
    return {}


def register_eager_annotation_hooks(model: torch.nn.Module) -> List[Any]:
    """Name kernels launched by an eager (non-compiled) model.

    PyTorch bakes module FQNs into kernels only for Inductor-compiled code. For an
    eager forward captured into a CUDA graph, wrap every submodule's forward in a
    ``mark_kernels({"module_name": "L.<fqn>"})`` scope. Scopes nest and merge key by
    key with the inner scope winning, so each kernel gets its innermost module's FQN
    and a parent's own ops (residual adds, etc.) get the parent's. The root module is
    skipped: its name would be empty.

    A module reachable under several names (e.g. the rotary embedding SGLang shares
    across all attention layers) gets one name per call: the path whose parent is the
    scope active when it is called, so shared modules are attributed to the layer that
    actually ran them rather than to the first path ``named_modules`` reports.

    Only register these hooks for the duration of a capture; they do nothing useful
    (and cost Python time) outside one. Returns the hook handles; pass them to
    ``remove_hooks`` after capture.
    """
    if not cuda_graph_annotations_enabled():
        return []
    import inspect

    from torch.cuda import graph_annotations

    kwargs = {}
    if "backward" in inspect.signature(graph_annotations.mark_kernels).parameters:
        # Inference only: no autograd nodes to attribute.
        kwargs["backward"] = False

    paths: Dict[int, List[str]] = {}
    modules: Dict[int, torch.nn.Module] = {}
    for name, module in model.named_modules(remove_duplicate=False):
        if name:
            paths.setdefault(id(module), []).append(name)
            modules[id(module)] = module

    active: List[str] = []  # FQNs of the scopes currently open, outermost first

    def fqn_for(module_id: int) -> str:
        candidates = paths[module_id]
        if len(candidates) > 1 and active:
            parent = active[-1]
            for candidate in candidates:
                if candidate.rpartition(".")[0] == parent:
                    return candidate
        return candidates[0]

    handles: List[Any] = []
    for module_id, module in modules.items():
        scopes: List[Any] = []

        def pre_hook(_module, _args, module_id=module_id, scopes=scopes):
            fqn = fqn_for(module_id)
            scope = graph_annotations.mark_kernels(
                {"module_name": f"L.{fqn}"}, **kwargs
            )
            scope.__enter__()
            scopes.append(scope)
            active.append(fqn)

        def post_hook(_module, _args, _output, scopes=scopes):
            if scopes:
                scopes.pop().__exit__(None, None, None)
                active.pop()

        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook))
    return handles


def remove_hooks(handles: List[Any]) -> None:
    for handle in handles:
        handle.remove()


def dump_cuda_graph_annotations() -> None:
    """Write every kernel annotation recorded so far to the configured path.

    The registry accumulates across captures, so calling this after each
    capture session leaves the last write complete.
    """
    path = cuda_graph_annotations_path()
    if not path or not cuda_graph_annotations_enabled():
        return
    from torch.cuda import graph_annotations

    annotations = {
        str(tools_id): value
        for tools_id, value in graph_annotations.get_kernel_annotations().items()
    }
    if not annotations:
        logger.warning(
            "SGLANG_CUDA_GRAPH_ANNOTATIONS_PATH is set but no kernel annotations "
            "were recorded; this needs a PyTorch with CUDA graph kernel "
            "annotations, cuda-bindings and CUDA driver/compat >= 13.1."
        )
        return
    names = {
        a["module_name"]
        for value in annotations.values()
        for a in value
        if isinstance(a, dict) and a.get("module_name")
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(annotations, f)
    logger.info(
        "Wrote %d kernel annotations (%d distinct modules) to %s",
        len(annotations),
        len(names),
        path,
    )
