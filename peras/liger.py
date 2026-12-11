"""Liger kernels for the models of both tracks, behind a switch that is off.

liger_kernel replaces the RMS norm, the rotary embedding and the SwiGLU of a transformers model by fused Triton
kernels. Its interface, as its documentation gives it (liger_kernel.transformers.monkey_patch):

    apply_liger_kernel_to_<family>(rope, cross_entropy, fused_linear_cross_entropy, rms_norm, swiglu, model)
    MODEL_TYPE_TO_APPLY_LIGER_FN        config.model_type -> that function

With `model` the function patches the modules of a loaded instance. Not every family's function takes every keyword,
so only those in its signature are passed.

The text tournament champion of 16 November 2026 loads its models through this package (liger-kernel 0.8.2) for the
architectures in ARCHITECTURES, which is the list taken here. Its loss kernels are of no use to this repository: they
compute a cross entropy against labels straight from hidden states, and both tracks need the logits (the distillation
loss against the teacher's, the per-example losses), so both stay off.

None of this has run. The kernels need CUDA, the package is not among the image's requirements, and the switch is
off: LIGER, set by PERAS_LIGER=1 in the environment at import and read at every call. apply() changes nothing unless
the switch is on, the model is on CUDA, its architecture is on the list, the package imports and knows the model
type. A failure is a warning, never an error; after a failure inside the package the instance may be patched in part.
"""

from __future__ import annotations

import inspect
import logging
import os

import torch

logger = logging.getLogger("peras")

LIGER = os.environ.get("PERAS_LIGER", "0") == "1"
# architectures the text champion turns the package on for (get_use_liger in its model_utility.py), lower case
ARCHITECTURES = frozenset(
    {
        "qwen2forcausallm",
        "llamaforcausallm",
        "gemma2forcausallm",
        "mixtralforcausallm",
        "mistralforcausallm",
        "qwen3forcausallm",
        "phi3forcausallm",
        "gemmaforcausallm",
        "graniteforcausallm",
    }
)
# the module kernels on, the two loss kernels off (see above)
KERNELS = {"rope": True, "rms_norm": True, "swiglu": True, "cross_entropy": False, "fused_linear_cross_entropy": False}


def _table():
    """The package's table of model types; an ImportError where the package (or Triton under it) is absent."""
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    return MODEL_TYPE_TO_APPLY_LIGER_FN


def apply(model, device) -> str:
    """Patch `model` (on `device`) with the module kernels when everything above holds. Returns what was done in a
    word: "off", "no cuda", "architecture", "no package", "model type", "failed" or "applied"; never raises."""
    if not LIGER:
        return "off"
    if torch.device(device).type != "cuda":
        return "no cuda"
    config = getattr(model, "config", None)
    architecture = type(model).__name__.lower()
    model_type = getattr(config, "model_type", None)
    if architecture not in ARCHITECTURES:
        logger.info("liger kernels: not applied, %s is not an architecture on the list", type(model).__name__)
        return "architecture"
    try:
        table = _table()
    except Exception as exc:
        logger.warning("liger kernels: the package cannot be imported (%s: %s)", type(exc).__name__, exc)
        return "no package"
    patch = table.get(model_type)
    if patch is None:
        logger.info("liger kernels: not applied, the package has no entry for the model type %r", model_type)
        return "model type"
    try:
        accepted = inspect.signature(patch).parameters
        kernels = {name: value for name, value in KERNELS.items() if name in accepted}
        patch(model=model, **kernels)
    except Exception as exc:
        logger.warning(
            "liger kernels: patching %s failed (%s: %s); the instance may be patched in part",
            type(model).__name__,
            type(exc).__name__,
            exc,
        )
        return "failed"
    logger.info(
        "liger kernels applied to %s (%s): %s",
        type(model).__name__,
        model_type,
        ", ".join(name for name, value in kernels.items() if value),
    )
    return "applied"
