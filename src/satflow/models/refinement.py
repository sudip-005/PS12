"""Learn temporal blend corrections from flow-aligned thermal images."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .baselines import endpoints, flow_sources, linear_interpolate


class BlendNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(4,16,3,padding=1), nn.ReLU(),
                                    nn.Conv2d(16,16,3,padding=1), nn.ReLU(),
                                    nn.Conv2d(16,1,3,padding=1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        # Bounded combination preserves the input thermal range.
        time = features[:,3:4].clamp(1e-6,1-1e-6)
        weight = torch.sigmoid(torch.logit(time) + self.layers(features))
        return features[:,:1]*(1-weight) + features[:,1:2]*weight


def features(a,b,t):
    left,right = flow_sources(a,b,t)
    valid = np.isfinite(a) & np.isfinite(b) & (np.isfinite(left) | np.isfinite(right))
    left = np.where(np.isfinite(left), left, right)
    right = np.where(np.isfinite(right), right, left)
    stack = np.stack((left,right,np.abs(right-left),np.full_like(a,t)))
    stack[:2] = (stack[:2]-250)/40
    stack[2] /= 40
    return np.nan_to_num(stack), valid


class LearnedInterpolator:
    def __init__(self, checkpoint, symmetric=False):
        self.symmetric = symmetric
        path = Path(checkpoint)
        package = torch.load(path,map_location="cpu",weights_only=True)
        if package["format"] != "satflow-blend-v1":
            raise ValueError("Incompatible model checkpoint")
        self.net = BlendNet().eval()
        self.net.load_state_dict(package["weights"])
        self.days = set(package["training_days"])
        self.times = [np.datetime64(s) for s in package.get('training_times',[])]
        self.provenance = dict(training_domain=package["domain"],
                               checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    @torch.inference_mode()
    def __call__(self,a,b,t=.5):
        a,b = endpoints(a,b,t)
        if t in (0,1):
            return linear_interpolate(a,b,t)
        inputs,valid = features(a,b,t)
        # Halo is the receptive field radius of the three convolution layers.
        result = np.empty_like(a)
        for y in range(0,a.shape[0],256):
            for x in range(0,a.shape[1],256):
                y0,x0 = max(y-3,0),max(x-3,0)
                tile = inputs[:,y0:y+259,x0:x+259]
                tensor = torch.from_numpy(tile[None])
                prediction = self.net(tensor)
                if self.symmetric:
                    reverse = torch.cat((tensor[:,1:2], tensor[:,:1], tensor[:,2:3], 1-tensor[:,3:4]), dim=1)
                    prediction = .5 * (prediction + self.net(reverse))
                out = prediction[0,0].numpy()
                region = result[y:y+256,x:x+256]
                region[:] = out[y-y0:y-y0+region.shape[0],x-x0:x-x0+region.shape[1]]*40+250
        result[~valid] = np.nan
        return result


def train(triplets, output, epochs, domain, days, seed=17, times=()):
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    net = BlendNet()
    optimizer = torch.optim.Adam(net.parameters(),lr=.002)
    patches = []
    for a,truth,b,t in triplets:
        inp,valid = features(a,b,t)
        valid &= np.isfinite(truth)
        target = np.nan_to_num((truth-250)/40)
        for y in range(0,a.shape[0],96):
            for x in range(0,a.shape[1],96):
                region = np.s_[y:y+96,x:x+96]
                if valid[region].sum() >= 32:
                    patches.append((inp[:,region[0],region[1]],target[region],valid[region]))
    if not patches:
        raise ValueError("No usable training triplets")
    for _ in range(epochs):
        for index in torch.randperm(len(patches)):
            inp, target, valid = patches[int(index)]
            pred = net(torch.from_numpy(inp[None]))[0,0]
            loss = (pred[valid]-torch.from_numpy(target)[valid]).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    path = Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(format="satflow-blend-v1",weights=net.state_dict(),domain=domain,
                    training_days=sorted(days), training_times=sorted(str(t) for t in times)),path)
