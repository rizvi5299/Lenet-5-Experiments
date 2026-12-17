# build LeNet-5 with a shared feature extractor for all experiments
# the baseline compares features with fixed RBF targets
# the modern models learn a linear classifier instead

import torch
from torch import nn
from torch.nn import functional as F


# use the scaled activation from the original LeNet-5 paper
class ScaledTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * torch.tanh(2 * x / 3)


activations = dict(scaled=ScaledTanh, relu=nn.ReLU, silu=nn.SiLU, gelu=nn.GELU)


# each feature map learns one weight and one bias shared by all its windows
class Subsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.full((channels, 1, 1), 0.25))
        self.bias = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x):
        # dividing by one gives the sum of each 2 by 2 window
        sums = F.avg_pool2d(x, kernel_size=2, divisor_override=1)
        return self.weight * sums + self.bias


def make_pool(method, channels):
    if method == 'learned':
        return Subsample(channels)
    if method == 'avg':
        return nn.AvgPool2d(2)
    if method == 'max':
        return nn.MaxPool2d(2)
    raise ValueError(f'Unknown pooling method: {method}')


# each string lists the S2 maps connected to one C3 map
connections = ['012', '123', '234', '345', '450', '501',
               '0123', '1234', '2345', '3450', '4501', '5012',
               '0134', '1245', '0235', '012345']


class LeNet(nn.Module):
    def __init__(self, activation='scaled', pooling='learned', prototypes=None):
        super().__init__()
        self.act = activations[activation]()

        self.c1 = nn.Conv2d(1, 6, 5)
        self.s2 = make_pool(pooling, 6)
        self.c3 = nn.Conv2d(6, 16, 5)
        self.s4 = make_pool(pooling, 16)
        self.c5 = nn.Conv2d(16, 120, 5)
        self.f6 = nn.Linear(120, 84)

        # Table I in LeCun et al (1998) specifies which C3 filters are active
        # each mask entry applies to an entire 5 by 5 kernel
        mask = torch.zeros(16, 6, 1, 1)
        for output_map, input_maps in enumerate(connections):
            for input_map in input_maps:
                mask[output_map, int(input_map)] = 1
        self.register_buffer('mask', mask)
        self.register_buffer('prototypes', prototypes)

        if prototypes is None:
            self.head = nn.Linear(84, 10)
        else:
            self.initialize_baseline()

    @torch.no_grad()
    def initialize_baseline(self):
        # scale the initial weights by the number of inputs per unit
        # the modern models keep the default PyTorch initialization
        layers = [(self.c1, 25), (self.s2, 4), (self.s4, 4),
                  (self.c5, 400), (self.f6, 120)]
        for layer, fan_in in layers:
            bound = 2.4 / fan_in
            layer.weight.uniform_(-bound, bound)
            layer.bias.zero_()

        # the number of connected input maps varies across C3 outputs
        for weights, input_maps in zip(self.c3.weight, connections):
            fan_in = 25 * len(input_maps)
            bound = 2.4 / fan_in
            weights.uniform_(-bound, bound)
        self.c3.bias.zero_()

    def features(self, x):
        # C1 and S2 reduce the image from 32 by 32 to 14 by 14
        x = self.c1(x)
        x = self.act(x)
        x = self.s2(x)
        x = self.act(x)

        # C3 uses only the connections allowed by the mask
        weights = self.c3.weight * self.mask
        x = F.conv2d(x, weights, self.c3.bias)
        x = self.act(x)
        x = self.s4(x)
        x = self.act(x)

        # C5 produces 120 single values and F6 converts them to 84 features
        x = self.c5(x)
        x = self.act(x)
        x = x.flatten(1)
        x = self.f6(x)
        return self.act(x)

    def forward(self, x):
        features = self.features(x)
        if self.prototypes is None:
            return self.head(features)

        # compare each image with all ten prototypes
        # negating the squared distances gives the closest class the highest score
        differences = features.unsqueeze(1) - self.prototypes
        distances = differences.square().sum(dim=2)
        return -distances
