"""Small convolutional network with dropout, usable for MC-dropout inference."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """conv(16)-pool-conv(32)-pool-dropout-fc(128)-dropout-fc(K).

    Deliberately small so that 40+ active learning runs fit on a 2-core CPU."""

    def __init__(self, in_ch=1, n_classes=10, img=28, p_drop=0.25, p_drop_fc=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.drop1 = nn.Dropout(p_drop)
        self.fc1 = nn.Linear(32 * (img // 4) ** 2, 128)
        self.drop2 = nn.Dropout(p_drop_fc)
        self.fc2 = nn.Linear(128, n_classes)

    def embed(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = self.drop1(torch.flatten(x, 1))
        return F.relu(self.fc1(x))

    def forward(self, x):
        return self.fc2(self.drop2(self.embed(x)))


def train_model(X, y, seed, steps=None, batch=64, lr=1e-3, wd=1e-4, in_ch=1, img=28):
    """Train a fresh network on (X, y) and return it.

    The number of gradient steps grows with the labeled-set size (about 30
    epochs) but is clipped to [500, 1000] so tiny sets are not undertrained and
    large ones stay affordable on a CPU.
    """
    torch.manual_seed(seed)
    model = SmallCNN(in_ch=in_ch, img=img)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    if steps is None:
        steps = int(np.clip(30 * n / batch, 500, 1000))
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=g)
        loss = F.cross_entropy(model(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X, bs=2000):
    model.eval()
    out = [F.softmax(model(torch.from_numpy(X[i:i + bs])), 1) for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


@torch.no_grad()
def embed(model, X, bs=2000):
    model.eval()
    return torch.cat([model.embed(torch.from_numpy(X[i:i + bs]))
                      for i in range(0, len(X), bs)]).numpy()


@torch.no_grad()
def mc_dropout_proba(model, X, T=20, bs=2000, seed=0):
    """Return T stochastic softmax outputs, shape (T, N, K), with dropout on.

    The convolutional features do not depend on dropout, so they are computed
    once per batch and only the dropout + dense layers are sampled T times.
    """
    torch.manual_seed(seed)
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        h = F.max_pool2d(F.relu(model.conv1(xb)), 2)
        h = torch.flatten(F.max_pool2d(F.relu(model.conv2(h)), 2), 1)
        samples = []
        for _ in range(T):
            z = F.dropout(h, model.drop1.p, training=True)
            z = F.relu(model.fc1(z))
            z = F.dropout(z, model.drop2.p, training=True)
            samples.append(F.softmax(model.fc2(z), 1))
        outs.append(torch.stack(samples))
    return torch.cat(outs, 1).numpy()


def accuracy(model, X, y):
    return float((predict_proba(model, X).argmax(1) == y).mean())
