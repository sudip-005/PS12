"""Reproduce the bundled initialization on procedural motion only."""
from satflow.demo import scene
from satflow.models.refinement import train
from pathlib import Path
import numpy as np


if __name__ == "__main__":
    examples = ((scene(i,0),scene(i,t),scene(i,1),t)
                for i,t in enumerate(np.random.default_rng(17).uniform(.15,.85,48)))
    train(examples, Path(__file__).resolve().parents[1]/"src/satflow/models/demo_blend.pt",
          epochs=5,domain="procedural thermal clouds",days=[])
