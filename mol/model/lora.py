"""LoRA adapters for Mol-1, so adaptation never touches the pretrained weights.

Mol-1 ships one way to adapt the model: ``finetune_demo.sh``, which updates all
577M parameters and writes a fresh 2.4 GB checkpoint. That is a poor fit for
what we want it for. We want several variants -- one per design task, per
target class, per data vintage -- and full fine-tuning gives us a 2.4 GB
artifact and a destroyed prior for each. It is also the wrong tool for the
data volume: the antibody manifest is ~18k instances, which is not enough to
move 577M parameters without losing what the base model knows.

LoRA adds a low-rank update ``W + (alpha/r) * B @ A`` beside each targeted
weight, trains only ``A`` and ``B``, and leaves ``W`` frozen. An adapter here
is about 20 MB at rank 16 and 10 MB at rank 8 -- under 1% of the 2.4 GB base
checkpoint -- so several can coexist against one base, and the base is
recoverable exactly because it was never written to.

Mol-1's only other parameter-efficient facility is a layer-selective learning
rate (``finetune_params_with_substring`` in ``mol/utils/training.py``), which
still updates pretrained weights. This module adds the real thing.

Usage::

    from mol.model import lora
    report = lora.inject(model, lora.LoRAConfig(r=16, alpha=32))
    lora.mark_only_lora_trainable(model)   # keeps the sequence head trainable
    ...                              # train
    lora.save_adapter(model, "adapter.pt")

    # later, against a pristine base checkpoint
    lora.load_adapter(model, "adapter.pt")

## Why a forward hook rather than a wrapper module

The obvious implementation replaces each targeted ``Linear`` with a wrapper
holding the original as a child. That renames every base weight --
``...linear_q.weight`` becomes ``...linear_q.base.weight`` -- so the pretrained
checkpoint no longer loads into the model, and Mol-1's
``try_load_checkpoint`` does a strict ``load_state_dict``. It also breaks
every ``isinstance`` check and attribute access elsewhere in the model.

Instead, the targeted module keeps its identity and gains two parameters plus
a forward hook. The state dict is the base state dict with ``lora_A``/
``lora_B`` keys *added*, so a stock checkpoint still loads (non-strict, with
only the LoRA keys reported missing) and a stock inference path still works.

## What must not be adapted, and why

Three places in Mol-1 read a linear layer's ``.weight`` **directly** instead
of calling the module, so a forward hook on them never runs and the adapter
would be silently inert:

* ``mol/model/triangular/triangular.py:493-503`` -- the fused triangle
  multiplicative kernel passes ``linear_a_p.weight``, ``linear_b_p.weight``,
  ``linear_a_g``/``b_g``, ``linear_z`` and ``linear_g`` as raw tensors.
* ``mol/model/triangular/flashpairformer.py:84-96`` -- ``_weights()``, which
  the FlashPairformer TMK3 kernel calls, does the same.
* ``mol/model/modules/transformer.py:152-163`` --
  ``_project_pair_bias_from_normalized`` folds ``linear_nobias_z.weight`` into
  a 1x1 ``conv2d`` to fuse a shared LayerNorm.

The first two are worse than inert: ``triangular.py:528-534`` *does* call the
module on the non-fused fallback path. An adapter there would train through
one kernel and be ignored by another, so the same weights would behave
differently depending on ``--triangle_multiplicative``. :data:`UNSAFE_TARGETS`
excludes all three, :func:`inject` refuses to adapt them rather than skipping
quietly, and :func:`unused_adapters` catches any bypass this list has not
anticipated by reporting adapters whose hook never fired.
"""

from __future__ import annotations

import fnmatch
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import torch
from torch import nn

log = logging.getLogger(__name__)

__all__ = [
    "LoRAConfig",
    "DEFAULT_ALSO_TRAINABLE",
    "LoRAReport",
    "DEFAULT_TARGETS",
    "ATTENTION_TARGETS",
    "TRANSITION_TARGETS",
    "UNSAFE_TARGETS",
    "ATOM_INPUT_TRAINABLE",
    "TARGET_SETS",
    "resolve_targets",
    "inject",
    "remove",
    "mark_only_lora_trainable",
    "lora_state_dict",
    "load_lora_state_dict",
    "save_adapter",
    "load_adapter",
    "merge",
    "unmerge",
    "is_merged",
    "injected_modules",
    "unused_adapters",
    "reset_call_counts",
    "trainable_parameter_summary",
]

# Attention projections: the canonical LoRA surface, and here it spans both
# trunk and decoder -- `*.attention.*` matches the 48 pairformer blocks, the
# 24 diffusion-transformer blocks and the atom encoder/decoder transformers.
ATTENTION_TARGETS: tuple[str, ...] = (
    "*.attention.linear_q",
    "*.attention.linear_k",
    "*.attention.linear_v",
    "*.attention.linear_o",
)

# The transition MLPs, which hold more parameters than attention does in this
# architecture (a single pairformer `single_transition` group is 28M x3).
# Worth adding when attention-only underfits; costs roughly 3x the adapter.
TRANSITION_TARGETS: tuple[str, ...] = (
    "*_transition.linear_no_bias_a",
    "*_transition.linear_no_bias_b",
    "*_transition.linear_no_bias",
    "*.conditioned_transition_block.linear_nobias_a1",
    "*.conditioned_transition_block.linear_nobias_a2",
    "*.conditioned_transition_block.linear_nobias_b",
)

DEFAULT_TARGETS: tuple[str, ...] = ATTENTION_TARGETS

#: The `lora.targets` config string -> the globs it names. A named set rather
#: than a free-form list because the two choices are a ladder and a typo in a
#: free-form glob is a silently smaller adapter.
TARGET_SETS: dict[str, tuple[str, ...]] = {
    "attention": ATTENTION_TARGETS,
    "attention+transitions": ATTENTION_TARGETS + TRANSITION_TARGETS,
}


def resolve_targets(name: str) -> tuple[str, ...]:
    """Look up a named target set, or say what the options were."""
    try:
        return TARGET_SETS[name]
    except KeyError:
        raise ValueError(
            f"unknown lora.targets {name!r}; expected one of "
            f"{sorted(TARGET_SETS)}") from None

# Modules whose weights are consumed directly by a fused kernel or folded into
# another op, so a forward hook on them would never run. See the module
# docstring for the three call sites.
# Deliberately NOT anchored with a leading ".": `*.tri_mul_in.*` fails to
# match a `tri_mul_in` at the top of a module tree, and a guard that misses
# an unsafe module is the exact silent failure it exists to prevent. The
# broader glob is a superset and cannot match anything else -- no other
# module name contains these substrings.
UNSAFE_TARGETS: tuple[str, ...] = (
    "*tri_mul_in.*",
    "*tri_mul_out.*",
    "*linear_nobias_z",
)

_ADAPTER_FORMAT = 1


@dataclass(frozen=True)
class LoRAConfig:
    """How much capacity to add, and where.

    ``r`` is the rank of the update and the main capacity knob; ``alpha``
    scales it, with the delta multiplied by ``alpha / r`` so that changing
    ``r`` does not also change the effective learning rate.
    """

    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    targets: tuple[str, ...] = DEFAULT_TARGETS
    exclude: tuple[str, ...] = ()
    # Opt out of the fused-kernel guard. Only correct if you have also
    # confirmed the kernel path in use calls the module rather than reading
    # its weight -- see the module docstring.
    allow_unsafe_targets: bool = False

    def __post_init__(self) -> None:
        if self.r < 1:
            raise ValueError(f"LoRA rank must be at least 1, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not self.targets:
            raise ValueError("LoRAConfig.targets is empty; nothing would be adapted")

    @property
    def scaling(self) -> float:
        return self.alpha / self.r

    def to_dict(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "targets": list(self.targets),
            "exclude": list(self.exclude),
            "allow_unsafe_targets": self.allow_unsafe_targets,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LoRAConfig":
        return cls(
            r=int(raw["r"]),
            alpha=float(raw["alpha"]),
            dropout=float(raw.get("dropout", 0.0)),
            targets=tuple(raw.get("targets", DEFAULT_TARGETS)),
            exclude=tuple(raw.get("exclude", ())),
            allow_unsafe_targets=bool(raw.get("allow_unsafe_targets", False)),
        )


@dataclass
class LoRAReport:
    """What :func:`inject` did."""

    adapted: list[str] = field(default_factory=list)
    skipped_unsafe: list[str] = field(default_factory=list)
    lora_parameters: int = 0
    base_parameters: int = 0

    @property
    def fraction(self) -> float:
        return self.lora_parameters / max(self.base_parameters, 1)

    def __str__(self) -> str:
        return (
            f"LoRA: {len(self.adapted)} module(s), "
            f"{self.lora_parameters / 1e6:.2f}M trainable of "
            f"{self.base_parameters / 1e6:.1f}M "
            f"({100 * self.fraction:.2f}%)"
        )


def _matches(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _is_unsafe(name: str, module: nn.Module) -> bool:
    """Known-bypassed modules, by name or by the kernel class they belong to."""
    if _matches(name, UNSAFE_TARGETS):
        return True
    # OpenfoldLinear (mol/model/triangular/layers.py:164) exists only to feed
    # the triangle kernels, which take its
    # weight directly. Catch it by type too, in case a layout change moves it
    # out from under the name patterns above.
    return type(module).__name__ == "OpenfoldLinear"


def _lora_forward_hook(module: nn.Module, inputs: tuple, output: torch.Tensor):
    """Add the low-rank delta to a module's own output.

    Running *after* the module means its forward is untouched, which matters
    for ``mol.model.modules.primitives.Linear``: it has a ``precision`` path
    that disables autocast and computes in a fixed dtype. Re-implementing
    ``F.linear`` here would silently drop that.
    """
    module._lora_calls += 1
    if module._lora_merged or not module._lora_enabled:
        return output

    x = inputs[0]
    if module.lora_dropout is not None:
        x = module.lora_dropout(x)
    delta = torch.nn.functional.linear(
        torch.nn.functional.linear(x.to(module.lora_A.dtype), module.lora_A),
        module.lora_B,
    )
    return output + delta.to(output.dtype) * module._lora_scaling


def inject(
    model: nn.Module,
    config: Optional[LoRAConfig] = None,
) -> LoRAReport:
    """Attach LoRA parameters to every ``Linear`` matching ``config.targets``.

    The adapter starts as an exact no-op: ``lora_B`` is zero-initialised, so
    the delta is zero and the model reproduces the base checkpoint bit for
    bit until training moves it. :func:`inject` is therefore safe to call
    before evaluating a baseline.
    """
    config = config or LoRAConfig()
    report = LoRAReport()
    report.base_parameters = sum(p.numel() for p in model.parameters())

    targeted: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not _matches(name, config.targets):
            continue
        if config.exclude and _matches(name, config.exclude):
            continue
        if _is_unsafe(name, module):
            report.skipped_unsafe.append(name)
            continue
        targeted.append((name, module))

    if report.skipped_unsafe and not config.allow_unsafe_targets:
        raise ValueError(
            f"{len(report.skipped_unsafe)} targeted module(s) have their "
            f"weights read directly by a fused kernel, so a LoRA hook on them "
            f"would never run -- and on the triangle modules the non-fused "
            f"fallback *does* call the module, so the adapter would apply on "
            f"one kernel path and not another. Refusing rather than adapting "
            f"something inert. Offenders include: "
            f"{', '.join(report.skipped_unsafe[:5])}"
            f"{' ...' if len(report.skipped_unsafe) > 5 else ''}. "
            f"Narrow `targets`, or set allow_unsafe_targets=True to skip them."
        )

    if not targeted:
        raise ValueError(
            f"No Linear module matched {list(config.targets)}. Nothing would "
            f"be trained. Check the patterns against model.named_modules()."
        )

    for name, module in targeted:
        _attach(module, config)
        report.adapted.append(name)
        report.lora_parameters += module.lora_A.numel() + module.lora_B.numel()

    log.info("%s", report)
    return report


def _attach(module: nn.Linear, config: LoRAConfig) -> None:
    if hasattr(module, "lora_A"):
        raise ValueError("module already has a LoRA adapter attached")

    weight = module.weight
    out_features, in_features = weight.shape
    factory = {"device": weight.device, "dtype": weight.dtype}

    lora_a = nn.Parameter(torch.empty(config.r, in_features, **factory))
    lora_b = nn.Parameter(torch.zeros(out_features, config.r, **factory))
    # A gets the usual Kaiming draw and B starts at zero, so the product --
    # and therefore the whole adapter -- is exactly zero at initialisation.
    nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))

    module.register_parameter("lora_A", lora_a)
    module.register_parameter("lora_B", lora_b)
    module.lora_dropout = nn.Dropout(config.dropout) if config.dropout > 0 else None
    module._lora_scaling = config.scaling
    module._lora_enabled = True
    module._lora_merged = False
    module._lora_calls = 0
    module._lora_handle = module.register_forward_hook(_lora_forward_hook)


def injected_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if hasattr(module, "lora_A")
    ]


def remove(model: nn.Module) -> int:
    """Detach every adapter, restoring the stock module tree."""
    count = 0
    for _, module in injected_modules(model):
        if module._lora_merged:
            unmerge_module(module)
        module._lora_handle.remove()
        del module._lora_handle
        del module.lora_A
        del module.lora_B
        del module.lora_dropout
        for attr in ("_lora_scaling", "_lora_enabled", "_lora_merged", "_lora_calls"):
            delattr(module, attr)
        count += 1
    return count


#: Parameters that are NOT adapters but must still train. Anything added to
#: the model from scratch belongs here -- it has no pretrained value to
#: preserve, so freezing it leaves it at its initialisation forever.
#:
#: ``design_sequence_head`` is the live case. It is zero-initialised, so a
#: frozen head emits a uniform distribution for the whole run, ``sequence_loss``
#: sits at exactly log(20) = 2.9957 and never moves, and nothing raises. A
#: training curve that is flat at a plausible-looking number is among the
#: hardest failures to notice.
DEFAULT_ALSO_TRAINABLE: tuple[str, ...] = (
    "design_sequence_head",
    # Zero-initialised: if the freeze catches it, it stays an exact
    # no-op for ever and the run looks identical to one without it.
    "design_mask_channel",
    "design_epitope_channel",
)

#: OPT-IN, for the geometric codebook only. ``AtomAttentionEncoder`` turns a
#: designed slot's reference card into its input vector, and under the
#: codebook every one of those cards is blank by construction: masking
#: leaves ``ref_pos`` at the origin, ``element`` at carbon, ``ref_mask`` at
#: 1 and ``ref_charge`` at 0, identical for all fourteen slots. The ONLY
#: thing that separates slot 0 from slot 13 is ``ref_atom_name_chars``, the
#: 4x64 character encoding of the names ``DS00``..``DS13``.
#:
#: That encoding is consumed by ``linear_no_bias_f``
#: (``modules/transformer.py:846``, 385 -> c_atom), which is pretrained on
#: real PDB atom names and has never seen the string ``DS00``. It matches no
#: glob in :data:`ATTENTION_TARGETS`, so under ``lora.targets=attention`` it
#: is FROZEN: the fourteen slot identities are fourteen arbitrary fixed
#: directions, and attention adapters can reweight them but cannot re-embed
#: them.
#:
#: Full training rather than an adapter, for two reasons. The projection is
#: ~49k parameters and a rank-16 LoRA on it would be ~8k -- so the adapter
#: is not the cheaper option, it is merely the more constrained one. And
#: what is wanted is a NEW input map for fourteen unseen tokens, which is
#: not a low-rank nudge to an existing one.
#:
#: Matches both instances by substring: the encoder inside
#: ``DiffusionModule`` (``modules/diffusion.py:341``), which is the one that
#: places atoms, and the encoder inside ``InputFeatureEmbedder``
#: (``modules/embedders.py:55``), which shapes the token representation.
#: Together ~98k parameters against the adapter's 5.06M.
#:
#: NOT in the default set. In sequence mode a designed residue keeps real
#: atom names, so there is no unseen vocabulary and unfreezing this would
#: change what every SFT run trains for no stated reason.
ATOM_INPUT_TRAINABLE: tuple[str, ...] = (
    "linear_no_bias_f",
)


# Every place the training loop reads a learning rate. Setting only `lr` is
# not enough: `adam.lr` and `af3_lr_scheduler.lr` are GlobalConfigValue("lr")
# and are RESOLVED AT CONFIG-PARSE TIME, so mutating `lr` afterwards leaves
# them at the old value -- and AlphaFold3LRScheduler stores its own `self.lr`
# and rewrites every param group from it, so the scheduler wins over the
# optimizer. Measured in xid 334: the override logged "0.0018 -> 0.0003" and
# the run still trained at 1.8e-3 for all 300 steps.
LR_KEYS: tuple[str, ...] = ("lr", "adam.lr", "af3_lr_scheduler.lr", "finetune.lr")


def apply_lr(configs: Any, lr: float, keys: Sequence[str] = LR_KEYS) -> list[str]:
    """
    Set the adapter learning rate everywhere it is read; return what changed.

    Returns the dotted keys actually updated so the caller can log them and a
    test can assert none was missed. A key whose block is absent is skipped
    rather than created.
    """
    changed = []
    for dotted in keys:
        node, *rest = dotted.split(".")
        target, leaf = configs, node
        for part in rest:
            if target is None or leaf not in target:
                target = None
                break
            target, leaf = target[leaf], part
        if target is None or leaf not in target:
            continue
        if target[leaf] != lr:
            target[leaf] = lr
            changed.append(dotted)
    return changed


def mark_only_lora_trainable(
    model: nn.Module,
    also_trainable: Iterable[str] = DEFAULT_ALSO_TRAINABLE,
) -> tuple[int, int]:
    """Freeze everything but the adapters. Returns ``(trainable, frozen)``.

    Freezing by ``requires_grad`` rather than by optimizer parameter groups is
    what makes this cheap: Mol-1's ``get_adamw`` filters on ``requires_grad``
    (``mol/utils/training.py:44``), so the frozen weights get no optimizer
    state, and autograd skips their gradients entirely.

    ``also_trainable`` is a list of substrings; any parameter whose name
    contains one stays trainable. See :data:`DEFAULT_ALSO_TRAINABLE`.
    """
    if not injected_modules(model):
        raise ValueError(
            "No LoRA adapters found; call inject() first. Freezing now would "
            "leave the model with nothing to train."
        )
    extra = tuple(also_trainable)
    trainable = frozen = 0
    kept: dict[str, int] = {}
    for name, param in model.named_parameters():
        is_adapter = name.endswith("lora_A") or name.endswith("lora_B")
        match = next((e for e in extra if e in name), None)
        if is_adapter or match is not None:
            param.requires_grad = True
            trainable += param.numel()
            if match is not None:
                kept[match] = kept.get(match, 0) + param.numel()
        else:
            param.requires_grad = False
            frozen += param.numel()
    for pattern, count in sorted(kept.items()):
        log.info("kept %s trainable alongside the adapters: %d parameters",
                 pattern, count)
    # A requested exception that matched nothing is almost always a renamed
    # module, and the symptom -- a head that never learns -- looks like a
    # modelling failure rather than a wiring one.
    for pattern in extra:
        if pattern not in kept:
            log.warning(
                "also_trainable pattern %r matched no parameter; if that "
                "module exists it is now FROZEN at its initialisation.",
                pattern)
    return trainable, frozen


def trainable_parameter_summary(model: nn.Module) -> str:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return (
        f"{trainable / 1e6:.2f}M trainable / {total / 1e6:.1f}M total "
        f"({100 * trainable / max(total, 1):.2f}%)"
    )


def set_enabled(model: nn.Module, enabled: bool) -> None:
    """Turn every adapter on or off, for an A/B against the base model."""
    for _, module in injected_modules(model):
        module._lora_enabled = enabled


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Just the adapter tensors, detached and on CPU."""
    return {
        f"{name}.{suffix}": getattr(module, suffix).detach().cpu()
        for name, module in injected_modules(model)
        for suffix in ("lora_A", "lora_B")
    }


def load_lora_state_dict(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    strict: bool = True,
) -> None:
    present = {
        f"{name}.{suffix}": (module, suffix)
        for name, module in injected_modules(model)
        for suffix in ("lora_A", "lora_B")
    }
    missing = sorted(set(present) - set(state))
    unexpected = sorted(set(state) - set(present))
    if strict and (missing or unexpected):
        raise ValueError(
            f"adapter does not match this model: {len(missing)} missing "
            f"(e.g. {missing[:3]}), {len(unexpected)} unexpected "
            f"(e.g. {unexpected[:3]}). The adapter was probably trained "
            f"against different targets or a different rank."
        )
    for key, tensor in state.items():
        if key not in present:
            continue
        module, suffix = present[key]
        target = getattr(module, suffix)
        if target.shape != tensor.shape:
            raise ValueError(
                f"{key}: adapter has shape {tuple(tensor.shape)} but this "
                f"model expects {tuple(target.shape)} -- most likely a "
                f"different LoRA rank."
            )
        with torch.no_grad():
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))


def save_adapter(
    model: nn.Module,
    path: str | Path,
    config: LoRAConfig,
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Write the adapter and the config needed to re-create it.

    The config travels with the weights on purpose: an adapter is meaningless
    without knowing which modules it belongs to and at what rank, and asking
    the user to remember that across runs is how adapters get silently loaded
    into the wrong slots.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_merged(model):
        raise ValueError(
            "adapters are merged into the base weights; call unmerge(model) "
            "before saving, or the saved tensors will not match the model."
        )
    torch.save(
        {
            "format": _ADAPTER_FORMAT,
            "config": config.to_dict(),
            "state": lora_state_dict(model),
            "metadata": metadata or {},
        },
        path,
    )
    return path


def load_adapter(
    model: nn.Module,
    path: str | Path,
    strict: bool = True,
) -> tuple[LoRAConfig, dict[str, Any]]:
    """Inject per the adapter's own config, then load its weights.

    Injects only if the model has no adapters yet, so this works both on a
    freshly built model and on one already prepared with a matching config.
    """
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    if blob.get("format") != _ADAPTER_FORMAT:
        raise ValueError(
            f"unsupported adapter format {blob.get('format')!r}; "
            f"this build writes format {_ADAPTER_FORMAT}"
        )
    config = LoRAConfig.from_dict(blob["config"])
    if not injected_modules(model):
        inject(model, config)
    load_lora_state_dict(model, blob["state"], strict=strict)
    return config, blob.get("metadata", {})


# --------------------------------------------------------------------------- #
# Merging
# --------------------------------------------------------------------------- #

def merge(model: nn.Module) -> int:
    """Fold every adapter into its base weight, in place.

    For inference only, and it does modify the in-memory weights -- the point
    is to pay no per-step cost for the adapter. The on-disk base checkpoint is
    never written to.

    :func:`unmerge` recomputes the delta and subtracts it, so it inverts this
    in exact arithmetic but **not bit-exactly in floating point**: a
    merge/unmerge round trip on Mol-1 moves fp32 weights by ~1e-8, which a
    full diffusion rollout amplifies to ~1e-4 A of coordinate drift. That is
    far below anything structurally meaningful, but it does accumulate, so
    treat merging as a one-way step for an inference session rather than
    something to toggle in a loop. Use :func:`set_enabled` to A/B the adapter
    against the base model -- that is exact, because it changes nothing.

    A merged adapter also becomes visible to the fused-kernel paths that read
    ``.weight`` directly, since the delta now lives in that tensor. That does
    not make those modules safe to *train*, which is what
    :data:`UNSAFE_TARGETS` is about.
    """
    count = 0
    for _, module in injected_modules(model):
        if module._lora_merged:
            continue
        with torch.no_grad():
            module.weight.add_(_delta(module))
        module._lora_merged = True
        count += 1
    return count


def unmerge_module(module: nn.Module) -> None:
    """Subtract the delta back out. Exact in real arithmetic, not in fp32."""
    with torch.no_grad():
        module.weight.sub_(_delta(module))
    module._lora_merged = False


def unmerge(model: nn.Module) -> int:
    count = 0
    for _, module in injected_modules(model):
        if module._lora_merged:
            unmerge_module(module)
            count += 1
    return count


def is_merged(model: nn.Module) -> bool:
    return any(module._lora_merged for _, module in injected_modules(model))


def _delta(module: nn.Module) -> torch.Tensor:
    return (module.lora_B @ module.lora_A).to(module.weight.dtype) * module._lora_scaling


# --------------------------------------------------------------------------- #
# The bypass guard
# --------------------------------------------------------------------------- #

def reset_call_counts(model: nn.Module) -> None:
    for _, module in injected_modules(model):
        module._lora_calls = 0


def unused_adapters(model: nn.Module) -> list[str]:
    """Adapters whose hook never fired since the last reset.

    Run one forward pass between :func:`reset_call_counts` and this, and
    anything listed is dead weight: the module's output is produced by a path
    that does not call it -- a fused kernel reading ``.weight``, a branch that
    is never taken, or a module left behind by a config change. This is the
    empirical backstop to :data:`UNSAFE_TARGETS`, which can only list the
    bypasses we already know about.
    """
    return [
        name
        for name, module in injected_modules(model)
        if module._lora_calls == 0
    ]
