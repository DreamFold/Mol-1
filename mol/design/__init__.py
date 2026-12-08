"""
Antibody CDR design: turning Mol-1's folding objective into a design one.
"""

from __future__ import annotations

import logging
from typing import Any

__all__ = ["check_config", "DesignConfigError"]

logger = logging.getLogger(__name__)


class DesignConfigError(ValueError):
    """A design configuration that cannot do what it says it will."""


def _get(configs: Any, *path: str, default: Any = None) -> Any:
    """Read a dotted path out of a ConfigDict or a plain dict, or `default`."""
    node = configs
    for key in path:
        if node is None:
            return default
        node = node[key] if isinstance(node, dict) and key in node else getattr(node, key, None)
    return default if node is None else node


def check_config(configs: Any) -> dict[str, bool]:
    """
    Fail loudly on a design config that is internally inconsistent.

    Returns ``{"sequence_head": bool, "lora": bool}`` so a caller can log what
    is actually switched on.

    Every check here corresponds to a failure that is otherwise SILENT -- a
    run that starts, consumes GPU hours, logs a plausible loss curve, and
    learns nothing. They are cheap, so they run on every start, including the
    all-off case where they do nothing.
    """
    head = bool(_get(configs, "design_sequence_head", "enable", default=False))
    mask_channel = bool(_get(configs, "design_mask_channel", "enable", default=False))
    epitope = bool(_get(configs, "design_epitope_channel", "enable", default=False))
    lora = bool(_get(configs, "lora", "enable", default=False))
    alpha = float(_get(configs, "loss", "weight", "design_sequence", default=0.0))
    strict = bool(_get(configs, "load_strict", default=True))
    ema_decay = float(_get(configs, "ema_decay", default=-1.0))
    ema_keywords = list(_get(configs, "ema_mutable_param_keywords", default=[]) or [])
    use_coords = bool(
        _get(configs, "design_sequence_head", "use_coordinates", default=False)
    )
    blanking = bool(_get(configs, "data", "design", "enable", default=False))
    confidence_only = bool(_get(configs, "train_confidence_only", default=False))

    if not (head or lora or alpha or mask_channel or epitope):
        return {"sequence_head": False, "lora": False, "mask_channel": False,
                "epitope": False}

    # The epitope channel reads `binding_type`, which only the blanker
    # writes. Without blanking the key is absent everywhere, the channel
    # reads UNSPECIFIED at every token, and it learns one constant offset.
    if epitope and not blanking:
        logger.warning(
            "design_epitope_channel.enable is True but data.design.enable is "
            "False, so no binding_type is ever written and the channel sees "
            "UNSPECIFIED everywhere. It will learn one constant offset.")

    # A channel with no marks to read. `specify_none` at 1.0 is a legitimate
    # control arm, but combined with the channel on it is almost always a
    # half-finished switch-off: the data side was disabled and the model side
    # forgotten, which spends parameters and reads as a null result.
    if epitope and blanking:
        if not bool(_get(configs, "data", "design", "specify_binding_sites",
                         default=True)):
            logger.warning(
                "design_epitope_channel.enable is True but "
                "data.design.specify_binding_sites is False, so no mark is "
                "ever computed and the channel is inert.")
        elif float(_get(configs, "data", "design", "specify_none",
                        default=0.7)) >= 1.0:
            logger.warning(
                "design_epitope_channel.enable is True but "
                "data.design.specify_none is 1.0, so every sample is "
                "unmarked and the channel is inert.")

    # The channel reads `design_mask` out of the feature dict, and the
    # featuriser only writes that key when the blanker ran. With blanking off
    # the mask is all-zeros at every position, so the embedding contributes
    # one constant vector everywhere -- harmless, and completely useless.
    if mask_channel and not blanking:
        logger.warning(
            "design_mask_channel.enable is True but data.design.enable is "
            "False, so no design_mask is ever written and the channel sees "
            "all zeros. It will learn one constant offset and nothing else."
        )

    # The geometry-reading variant needs an SE(3)-invariant feature extractor
    # (`mol/design/geometry.py` on rilango/mol1_gen) that is not ported. The
    # head would otherwise be built with c_geom=0 and silently ignore the
    # flag, which is the kind of lie that costs a day of A/B confusion.
    if head and use_coords:
        raise DesignConfigError(
            "design_sequence_head.use_coordinates is True, but the geometry "
            "feature extractor is not ported yet, so the head would read the "
            "trunk alone and the flag would do nothing. Set it to False."
        )

    # A head with nothing blanked. Every batch would reach the loss with an
    # empty design mask and the term would be a connected zero at every step.
    # A warning rather than an error because an eval-only run legitimately
    # enables the head without the blanker -- but the signature is worth
    # naming, because it is distinctive: the loss reads exactly 0.0, not the
    # 2.9957 of an untrained head.
    if head and alpha and not blanking:
        logger.warning(
            "design_sequence_head.enable is True and loss.weight."
            "design_sequence=%s, but data.design.enable is False, so nothing "
            "is ever blanked. design_sequence_loss will read exactly 0.0 at "
            "every step and the head will not learn.", alpha
        )

    # A schedule that is not a distribution. numpy's `choice` would raise
    # "probabilities do not sum to 1" deep inside the first dataloader
    # worker, which surfaces as an opaque worker crash minutes into a run.
    if bool(_get(configs, "data", "design", "enable", default=False)):
        from mol.design.epitope_channel import resolve_probs

        names = ("specify_binding", "specify_not_binding",
                 "specify_binding_not_binding", "specify_none")
        probs = {n: float(_get(configs, "data", "design", n))
                 for n in names
                 if _get(configs, "data", "design", n) is not None}
        if probs:
            try:
                resolve_probs(probs)
            except ValueError as exc:
                raise DesignConfigError(f"data.design: {exc}") from exc

    # A target set the injector will reject. Caught here so it fails in the
    # first second rather than after the 577M model has been built and moved
    # to the device.
    if lora:
        targets = str(_get(configs, "lora", "targets", default="attention"))
        if targets not in ("attention", "attention+transitions"):
            raise DesignConfigError(
                f"lora.targets must be 'attention' or "
                f"'attention+transitions', got {targets!r}."
            )
        rank = int(_get(configs, "lora", "rank", default=16))
        if rank < 1:
            raise DesignConfigError(f"lora.rank must be at least 1, got {rank}.")

    # Confidence-only finetuning asserts alpha_diffusion == 0, so there is no
    # structure objective left to keep the trunk honest while the head trains.
    if head and confidence_only:
        raise DesignConfigError(
            "design_sequence_head.enable is True with train_confidence_only, "
            "which switches the diffusion and distogram losses off. The "
            "sequence head would be the only gradient into the trunk. Pick "
            "one."
        )

    # A loss term with nothing to produce its input. The loss would look for
    # logits, find none, and either skip in silence or raise deep in a step.
    if alpha and not head:
        raise DesignConfigError(
            f"loss.weight.design_sequence={alpha} but design_sequence_head.enable "
            "is False, so nothing will ever emit sequence logits. Enable the "
            "head, or set design_sequence to 0."
        )

    # A head with no gradient. It would sit at its zero init, emit uniform
    # logits forever, and the loss would read exactly ln(20) = 2.9957 at every
    # step -- which looks like a model that is simply not learning yet.
    if head and not alpha:
        logger.warning(
            "design_sequence_head.enable is True but loss.weight.design_sequence "
            "is 0, so the head receives no gradient and its loss will sit at "
            "ln(20) = 2.9957 forever. Intentional only for an A/B control."
        )

    # New modules add state-dict keys the released checkpoint has no weights
    # for, so a strict load raises. Say so here, with the fix, rather than
    # letting torch raise a 4000-key diff at minute two.
    if (head or lora or mask_channel or epitope) and strict:
        raise DesignConfigError(
            "design_sequence_head and/or lora are enabled, which add state-dict "
            "keys the released checkpoint does not have, but load_strict is "
            "True. Pass --load_strict false, and narrow it back down with "
            "mol.design.sequence_head.check_missing_keys() after the load."
        )

    # EMA tracks only parameters matching a keyword. Evaluation reads the EMA
    # copy, so a head missing from this list trains in the live weights and is
    # evaluated at its init -- invisible in the training curve.
    # `EMA` keeps a parameter when one of its keywords is a SUBSTRING of the
    # parameter name, and it strips blanks first -- so the shipped default
    # `[""]` leaves no keywords at all, which it reads as "every parameter".
    # Testing it the other way round (`name in kw`) rejects that default and
    # refuses to start a run whose EMA already covers the new modules.
    keywords = [kw.strip() for kw in ema_keywords if str(kw).strip()]
    if ema_decay > 0 and keywords:
        missing = [name for name, on in (("lora_", lora),
                                         ("design_sequence_head", head),
                                         ("design_mask_channel", mask_channel),
                                         ("design_epitope_channel", epitope))
                   if on and not any(kw in name or name in kw
                                     for kw in keywords)]
        if missing:
            raise DesignConfigError(
                f"ema_decay={ema_decay} is on but {missing} are not covered by "
                f"ema_mutable_param_keywords={ema_keywords}. Their EMA copies "
                "would stay at init while the live weights trained, and "
                "evaluation reads the EMA copy. Add them."
            )

    logger.info("design: sequence_head=%s lora=%s mask_channel=%s "
                "epitope=%s design_sequence=%s",
                head, lora, mask_channel, epitope, alpha)
    return {"sequence_head": head, "lora": lora, "mask_channel": mask_channel,
            "epitope": epitope}
