from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def error_gain(reference, classical, candidate):
    """Positive values mean the candidate reduces absolute error, in source units."""
    valid = np.isfinite(reference) & np.isfinite(classical) & np.isfinite(candidate)
    gain = np.abs(classical-reference) - np.abs(candidate-reference)
    return np.where(valid, gain, np.nan)


def save_diagnostic(path, reference, classical, candidate, time, method):
    gain = error_gain(reference, classical, candidate)
    stride = max(1, (max(reference.shape)+599)//600)
    view = np.s_[::stride, ::stride]
    lo, hi = np.nanpercentile(reference, [1,99])
    limit = max(.1, float(np.nanpercentile(np.abs(gain), 98)))
    fig, axes = plt.subplots(1,4,figsize=(14,4),layout="constrained")
    for ax,arr,title in zip(axes,(reference,classical,candidate,gain),
                            ("Observation","Classical flow",method,"Error reduction (K)")):
        if ax is axes[-1]:
            image = ax.imshow(arr[view],cmap="RdBu",vmin=-limit,vmax=limit)
            fig.colorbar(image,ax=ax,shrink=.7)
        else:
            ax.imshow(arr[view],cmap="gray",vmin=lo,vmax=hi)
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(f"{time} UTC     Blue: lower error with neural interpolation    Red: higher error")
    fig.savefig(Path(path),dpi=105)
    plt.close(fig)
