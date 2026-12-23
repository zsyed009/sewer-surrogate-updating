"""The surrogate models and the ways to update them when new storms arrive.

    No CL             train on the new storms only
    Expanding Window  train a new model on all storms so far
    EWC               keep the weights that mattered for the earlier storms close to their old values
    Replay            mix a few stored runs of earlier storms into the training
    VCL               Bayesian network; the old weights are the starting belief (prior) for the new task
    VCL+Replay        VCL with stored runs
"""
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

METHODS = ["No CL", "Expanding Window", "EWC", "Replay", "VCL", "VCL+Replay"]

BATCH_SIZE = 128
LEARNING_RATE = 0.001
STORED_RUNS = 2500           # Replay: size of the memory
REPLAY_SHARE = 0.3           # Replay: stored runs per batch (38 for a batch of 128)
EWC_STRENGTH = 0.1
VCL_STRENGTH = 0.3           # weight of the prior when the model is updated
VCL_BASE_STRENGTH = 1.0      # weight of the prior for the baseline storms
VCL_NOISE = 0.1
VCL_SAMPLES = 5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(x, y, shuffle=True):
    return DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)), batch_size=BATCH_SIZE, shuffle=shuffle)


# ---------------------------------------------------------------- networks

class Network(nn.Module):
    """Three hidden layers with 256 neurons each."""

    def __init__(self, n_inputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_inputs, 256), nn.ReLU(),
                                    nn.Linear(256, 256), nn.ReLU(),
                                    nn.Linear(256, 256), nn.ReLU(),
                                    nn.Linear(256, 1))

    def forward(self, x):
        return self.layers(x).view(-1)


class BayesianLayer(nn.Module):
    """Every weight is a normal distribution: mean mu and standard deviation softplus(rho)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(n_out, n_in).uniform_(-0.2, 0.2))
        self.weight_rho = nn.Parameter(torch.empty(n_out, n_in).uniform_(-5, -4))
        self.bias_mu = nn.Parameter(torch.empty(n_out).uniform_(-0.2, 0.2))
        self.bias_rho = nn.Parameter(torch.empty(n_out).uniform_(-5, -4))

    def forward(self, x, sample):
        weight, bias = self.weight_mu, self.bias_mu
        if sample:
            weight = weight + F.softplus(self.weight_rho) * torch.randn_like(weight)
            bias = bias + F.softplus(self.bias_rho) * torch.randn_like(bias)
        return F.linear(x, weight, bias)


class BayesianNetwork(nn.Module):
    """Same size as Network, with a distribution for every weight."""

    def __init__(self, n_inputs):
        super().__init__()
        self.layers = nn.ModuleList([BayesianLayer(n_inputs, 256), BayesianLayer(256, 256),
                                     BayesianLayer(256, 256), BayesianLayer(256, 1)])

    def forward(self, x, sample=False):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, sample))
        return self.layers[-1](x, sample).view(-1)

    @torch.no_grad()
    def start_from(self, network):
        """Takes the weights of a trained Network as means, with small standard deviations."""
        linear = [layer for layer in network.layers if isinstance(layer, nn.Linear)]
        for bayesian, plain in zip(self.layers, linear):
            bayesian.weight_mu.copy_(plain.weight)
            bayesian.bias_mu.copy_(plain.bias)
            bayesian.weight_rho.fill_(-6)
            bayesian.bias_rho.fill_(-6)

    def copy_of_weights(self):
        return {name: value.detach().clone() for name, value in self.named_parameters()}

    def distance_to(self, prior=None):
        """KL divergence between the weights and the prior (standard normal if no prior is given)."""
        weights, total = dict(self.named_parameters()), 0.0
        for name in weights:
            if name.endswith("_rho"):
                continue
            rho = name.replace("_mu", "_rho")
            mean, std = weights[name], F.softplus(weights[rho])
            prior_mean = prior[name] if prior else torch.zeros_like(mean)
            prior_std = F.softplus(prior[rho]) if prior else torch.ones_like(std)
            total = total + 0.5 * torch.sum(2 * torch.log(prior_std) - 2 * torch.log(std)
                                            + (std ** 2 + (mean - prior_mean) ** 2) / prior_std ** 2 - 1)
        return total


# ---------------------------------------------------------------- tools of the update methods

class Memory:
    """Replay: stores a fixed number of runs, shared equally by all tasks seen so far."""

    def __init__(self):
        self.tasks = []                                  # one (inputs, volumes) pair per task

    def add(self, x, y):
        share = STORED_RUNS // (len(self.tasks) + 1)
        self.tasks = [self.pick(*task, share) for task in self.tasks + [(x, y)]]

    @staticmethod
    def pick(x, y, n):
        chosen = np.random.choice(len(x), size=min(n, len(x)), replace=False)
        return x[chosen], y[chosen]

    def draw(self, n):
        x = np.concatenate([task[0] for task in self.tasks])
        y = np.concatenate([task[1] for task in self.tasks])
        x, y = self.pick(x, y, n)
        return torch.tensor(x), torch.tensor(y)


class WeightProtection:
    """EWC: a penalty for changing the weights that mattered for the earlier storms."""

    def __init__(self):
        self.importance, self.old_weights = {}, {}

    def update(self, network, x, y):
        """Importance of a weight = mean squared gradient of the error, scaled to a mean of 1."""
        squared = {name: torch.zeros_like(w) for name, w in network.named_parameters()}
        for xb, yb in batches(x, y, shuffle=False):
            network.zero_grad()
            F.mse_loss(network(xb), yb).backward()
            for name, w in network.named_parameters():
                squared[name] += w.grad ** 2
        network.zero_grad()
        mean = sum(s.sum() for s in squared.values()) / sum(s.numel() for s in squared.values())
        for name, w in network.named_parameters():
            self.importance[name] = self.importance.get(name, 0) + squared[name] / mean
            self.old_weights[name] = w.detach().clone()

    def penalty(self, network):
        return EWC_STRENGTH * sum((self.importance[name] * (w - self.old_weights[name]) ** 2).sum()
                                  for name, w in network.named_parameters())


# ---------------------------------------------------------------- the surrogate

class Surrogate:
    """One surrogate and its update method. Call train() once for the baseline storms and once per task."""

    def __init__(self, method, n_inputs, epochs=40):
        self.method, self.n_inputs, self.epochs = method, n_inputs, epochs
        self.bayesian = method.startswith("VCL")
        self.memory = Memory() if "Replay" in method else None
        self.protection = WeightProtection() if method == "EWC" else None
        self.prior = None                                # VCL: weights after the previous task
        self.network = BayesianNetwork(n_inputs) if self.bayesian else Network(n_inputs)
        self.reset_optimizer()

    def reset_optimizer(self):
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)

    def predict(self, x):
        with torch.no_grad():
            return self.network(torch.tensor(x)).numpy()

    def train(self, x, y, first_task=False):
        if self.bayesian and first_task:                 # start from a plain network trained on the same runs
            plain = Surrogate("No CL", self.n_inputs, self.epochs)
            plain.train(x, y)
            self.network.start_from(plain.network)
        if self.bayesian:
            self.reset_optimizer()

        for _ in range(self.epochs):
            for xb, yb in batches(x, y):
                self.optimizer.zero_grad()
                if self.memory and self.memory.tasks:
                    x_old, y_old = self.memory.draw(max(1, int(len(xb) * REPLAY_SHARE)))
                    xb, yb = torch.cat([xb, x_old]), torch.cat([yb, y_old])
                self.error(xb, yb, len(x)).backward()
                self.optimizer.step()

    def error(self, xb, yb, n_runs):
        if self.bayesian:
            strength = VCL_STRENGTH if self.prior else VCL_BASE_STRENGTH
            misfit = sum(F.mse_loss(self.network(xb, sample=True), yb) for _ in range(VCL_SAMPLES)) / VCL_SAMPLES
            return 0.5 * misfit / VCL_NOISE ** 2 + strength * self.network.distance_to(self.prior) / n_runs
        error = F.mse_loss(self.network(xb), yb)
        if self.protection and self.protection.importance:
            error = error + self.protection.penalty(self.network)
        return error

    def remember(self, x, y):
        """After a task: store what the next update needs."""
        if self.memory:
            self.memory.add(x, y)
        if self.protection:
            self.protection.update(self.network, x, y)
        if self.bayesian:
            self.prior = self.network.copy_of_weights()
