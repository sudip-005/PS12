"""Learn bounded spatial corrections to bidirectionally aligned brightness temperatures."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baselines import endpoints, linear_interpolate
from .refinement import features


def motion_features(a, b, t):
    planes, valid = features(a, b, t)
    return np.concatenate((planes, valid[None].astype("float32")))


class MotionNet(nn.Module):
    # The convolutional radius is five pixels and the sampling offset is at most three.
    halo = 9

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 20, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(20, 20, 3, padding=2, dilation=2), nn.LeakyReLU(.1),
            nn.Conv2d(20, 16, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(16, 5, 3, padding=1))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, inputs):
        n, _, h, w = inputs.shape
        params = self.encoder(inputs)
        t = inputs[:, 3:4].clamp(1e-6, 1-1e-6)
        valid = inputs[:, 4:5]
        y, x = torch.meshgrid(torch.arange(h, device=inputs.device, dtype=inputs.dtype),
                              torch.arange(w, device=inputs.device, dtype=inputs.dtype), indexing="ij")
        base = torch.stack(((2*x+1)/w-1, (2*y+1)/h-1), dim=-1)
        scale = inputs.new_tensor((2/w, 2/h))
        aligned = []
        for i, fraction in enumerate((t, 1-t)):
            value = inputs[:, i:i+1]
            shift = params[:, 2*i:2*i+2].tanh() * (3 * (4*t*(1-t)))
            grid = base + shift.permute(0,2,3,1) * scale
            sample = F.grid_sample(torch.cat((value*valid, valid), dim=1), grid,
                                   padding_mode="border", align_corners=False)
            aligned.append(torch.where(sample[:,1:2] > .999, sample[:,:1], value))
        weight = torch.sigmoid(torch.logit(t) + params[:, 4:5])
        return (1-weight)*aligned[0] + weight*aligned[1]


class MotionInterpolator:
    def __init__(self, checkpoint):
        path = Path(checkpoint)
        package = torch.load(path, map_location="cpu", weights_only=True)
        if package.get("format") != "satflow-motion-v1":
            raise ValueError("Expected a SatFlow spatial motion checkpoint")
        self.net = MotionNet().eval()
        self.net.load_state_dict(package["weights"])
        self.times = [np.datetime64(s) for s in package["development_times"]]
        self.days = {str(t.astype("datetime64[D]")) for t in self.times}
        self.provenance = dict(training_domain=package["domain"], model_architecture="motion-v1",
                               checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    @torch.inference_mode()
    def __call__(self, a, b, t=.5):
        a, b = endpoints(a, b, t)
        if t in (0, 1):
            return linear_interpolate(a, b, t)
        data = motion_features(a, b, t)
        return predict_planes(self.net, data)


@torch.inference_mode()
def predict_planes(net, data):
    h, w = data.shape[1:]
    result = np.empty((h, w), dtype="float32")
    halo = net.halo
    for y in range(0, h, 256):
        for x in range(0, w, 256):
            y0, x0 = max(0, y-halo), max(0, x-halo)
            tile = data[:, y0:y+256+halo, x0:x+256+halo]
            out = net(torch.from_numpy(tile[None]))[0,0].numpy()
            region = result[y:y+256, x:x+256]
            region[:] = out[y-y0:y-y0+region.shape[0], x-x0:x-x0+region.shape[1]]*40+250
    result[data[4] == 0] = np.nan
    return result


def gradient_loss(pred, truth, valid):
    loss = pred.sum()*0
    for dim in (-1,-2):
        mask = valid.narrow(dim,0,valid.size(dim)-1) & valid.narrow(dim,1,valid.size(dim)-1)
        if mask.any():
            loss = loss + (pred.diff(dim=dim)-truth.diff(dim=dim))[mask].abs().mean()
    return loss/2


def training_patches(records, rng):
    # First cover each scene with tiles, then repeat high-edge/high-change tiles.
    tiles, scores = [], []
    for planes, truth in records:
        h, w = truth.shape
        size = min(80, h, w)
        for y in range(0, h, size):
            for x in range(0, w, size):
                region = np.s_[min(y,h-size):min(y,h-size)+size, min(x,w-size):min(x,w-size)+size]
                p = planes[:,region[0],region[1]]
                g = truth[region]
                valid = np.isfinite(g) & (p[4] > 0)
                if valid.sum() < 32:
                    continue
                dx = valid[:,1:] & valid[:,:-1]
                contrast = np.abs(np.diff(g, axis=1))[dx].mean() if dx.any() else 0
                scores.append(float(contrast + 10*p[2][valid].mean()))
                tiles.append((p, g, valid))
    if not tiles:
        raise ValueError("No valid training patches")
    harder = np.flatnonzero(scores >= np.quantile(scores,.75))
    order = np.concatenate((np.arange(len(tiles)),rng.choice(harder, size=len(tiles)//3)))
    for idx in rng.permutation(order):
        yield tiles[idx]


def train_motion(train, validation, path, epochs, times, domain, seed=17):
    if epochs < 1 or not train or not validation:
        raise ValueError("Training requires positive epochs and separate training and validation scenes")
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rng = np.random.default_rng(seed)
    net = MotionNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    history, best, best_weights = [], float("inf"), None
    for epoch in range(epochs):
        net.train()
        for p, g, mask in training_patches(train, rng):
            if rng.random()<.5:
                p = p.copy()
                p[[0,1]] = p[[1,0]]
                p[3] = 1-p[3]
            pred = net(torch.from_numpy(p[None]))[0,0]
            truth = torch.from_numpy(np.nan_to_num((g-250)/40))
            valid = torch.from_numpy(mask)
            loss = F.smooth_l1_loss(pred[valid], truth[valid], beta=.05) + .2*gradient_loss(pred,truth,valid)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        net.eval()
        errors = []
        for p, g in validation:
            error = np.abs(predict_planes(net,p)-g)
            if np.isfinite(error).any():
                errors.append(float(np.nanmean(error)))
        if not errors:
            raise ValueError("Validation has no jointly valid pixels")
        score = float(np.mean(errors))
        history.append(dict(epoch=epoch+1, validation_mae_K=score))
        if score < best:
            best = score
            best_weights = {k:v.detach().clone() for k,v in net.state_dict().items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(dict(format="satflow-motion-v1",weights=best_weights,domain=domain,seed=seed,
                        development_times=sorted(set(map(str,times))),history=history),tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return history
