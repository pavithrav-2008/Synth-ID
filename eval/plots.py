"""Survival curves and attack bar charts from one or more ``evaluate()`` results.

``results`` is a mapping ``label -> evaluate() output`` (e.g. {"protect": r1, "random noise": r2}),
so every plot compares methods on the same axes. Uses matplotlib's object API (no pyplot state).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from matplotlib.figure import Figure

XLABELS = {"jpeg": "JPEG quality", "webp": "WebP quality", "rescale": "downscale factor",
           "crop": "kept side fraction", "blur": "Gaussian sigma (px)", "diffusion": "img2img strength"}
LOWER_IS_STRONGER = ("_cos",)  # for cosine similarity, lower means more disruption


def curve_families(result: Mapping) -> List[str]:
    """Families with at least two numeric points, in suite order."""
    counts: Dict[str, int] = {}
    for v in result["survival"].values():
        if v["param"] is not None and v["family"] != "identity":
            counts[v["family"]] = counts.get(v["family"], 0) + 1
    return [f for f, c in counts.items() if c >= 2]


def _series(result: Mapping, family: str, metric: str):
    pts = sorted((v["param"], v["metrics"][metric]) for v in result["survival"].values()
                 if v["family"] == family and v["param"] is not None and metric in v["metrics"])
    return [p for p, _ in pts], [s["mean"] for _, s in pts], [s["std"] for _, s in pts]


def _ylabel(metric: str) -> str:
    hint = " (lower = more disrupted)" if metric.endswith(LOWER_IS_STRONGER) else ""
    return metric + hint


def plot_survival(results: Mapping[str, Mapping], metric: str, families: Optional[Sequence[str]] = None,
                  title: Optional[str] = None) -> Figure:
    first = next(iter(results.values()))
    fams = list(families) if families is not None else curve_families(first)
    fig = Figure(figsize=(4.0 * max(1, len(fams)), 3.4), layout="constrained")
    axes = fig.subplots(1, max(1, len(fams)), squeeze=False)[0]
    if not fams:
        axes[0].text(0.5, 0.5, "no numeric attack families", ha="center", va="center")
        axes[0].set_axis_off()
        return fig
    for ax, fam in zip(axes, fams):
        for label, res in results.items():
            xs, mean, std = _series(res, fam, metric)
            if not xs:
                continue
            line, = ax.plot(xs, mean, marker="o", ms=4, label=label)
            ax.fill_between(xs, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                            color=line.get_color(), alpha=0.15, lw=0)
            ref = res["survival"].get("identity", {}).get("metrics", {}).get(metric)
            if ref is not None:  # dotted line = value with no attack
                ax.axhline(ref["mean"], color=line.get_color(), ls=":", lw=1)
        ax.set_title(fam)
        ax.set_xlabel(XLABELS.get(fam, "parameter"))
        ax.set_ylabel(_ylabel(metric))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    if title:
        fig.suptitle(title)
    return fig


def plot_attacks(results: Mapping[str, Mapping], metric: str,
                 kinds: Iterable[str] = ("identity", "chain", "purifier")) -> Figure:
    """Grouped bars for attacks that are not part of a curve (re-upload chains, purifiers)."""
    kinds = set(kinds)
    first = next(iter(results.values()))
    names = [n for n, v in first["survival"].items() if v["kind"] in kinds and metric in v["metrics"]]
    fig = Figure(figsize=(max(5.0, 0.7 * len(names) * len(results) + 2), 3.8), layout="constrained")
    ax = fig.subplots()
    width = 0.8 / max(1, len(results))
    for j, (label, res) in enumerate(results.items()):
        xs = [i + (j - (len(results) - 1) / 2) * width for i in range(len(names))]
        ms = [res["survival"].get(n, {}).get("metrics", {}).get(metric, {"mean": float("nan"), "std": 0.0})
              for n in names]
        ax.bar(xs, [m["mean"] for m in ms], width, yerr=[m["std"] for m in ms], capsize=2, label=label)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(_ylabel(metric))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    return fig


def available_metrics(result: Mapping) -> List[str]:
    keys: List[str] = []
    for v in result["survival"].values():
        keys += [k for k in v["metrics"] if k not in keys]
    return keys
