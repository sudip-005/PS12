from __future__ import annotations

from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np


def save_gif(frames: list[np.ndarray], output_path: str | Path, fps: int = 4, cmap: str = "gray") -> None:
    if not frames:
        raise ValueError("Cannot create animation from an empty frame list.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    ax.axis("off")
    image = ax.imshow(frames[0], cmap=cmap, animated=True)

    def update(index: int):
        image.set_array(frames[index])
        return [image]

    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=True)
    ani.save(output, writer="pillow", fps=fps)
    plt.close(fig)

