# load MNIST and Oracle-MNIST and prepare 32 by 32 inputs for LeNet-5
# both datasets use the same preprocessing and different thresholds for the targets

from pathlib import Path
import gzip
from urllib.request import urlopen

import numpy as np
import torch
from torchvision.datasets import MNIST
from torch.nn.functional import pad, interpolate


def oracle(split, kind):
    # Oracle-MNIST stores images and labels in separate compressed IDX files
    # download each file once and reuse the local copy on later runs
    suffix = 'idx3' if kind == 'images' else 'idx1'
    name = f'{split}-{kind}-{suffix}-ubyte.gz'
    file = Path('data/oracle') / name
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        url = 'https://raw.githubusercontent.com/wm-bupt/oracle-mnist/main/data/oracle/'
        with urlopen(url + name, timeout=90) as response:
            raw = response.read()
        gzip.decompress(raw)
        file.write_bytes(raw)
    with gzip.open(file) as stream:
        raw = stream.read()
    # check the file type and dimensions before reading the pixel or label bytes
    count = 27222 if split == 'train' else 3000
    shape = (count, 28, 28) if kind == 'images' else (count,)
    header = np.frombuffer(raw, dtype='>u4', count=len(shape)+1)
    if tuple(header) != (2048 + len(shape), *shape):
        raise ValueError(f'Unexpected IDX header in {file}')
    values = np.frombuffer(raw, np.uint8, offset=header.nbytes)
    return torch.from_numpy(values.copy()).reshape(shape)


def load(name, train=True):
    if name == 'mnist':
        dataset = MNIST('data', train=train, download=True)
        images, labels = dataset.data, dataset.targets
    else:
        split = 'train' if train else 't10k'
        images, labels = oracle(split, 'images'), oracle(split, 'labels')
        # use the top border to detect a light background
        if images[:, 0].float().mean() > 127:
            images = 255 - images

    # add a grayscale channel and a two-pixel border on each side
    # map the pixel range from [0, 255] to [-0.1, 1.175]
    images = images.unsqueeze(1).float()
    padded = pad(images, (2, 2, 2, 2))
    normalized = (padded / 255) * 1.275 - 0.1
    return normalized, labels.long()


def make_prototypes(x, y, dataset):
    # average unpadded training images separately for each class
    images = x[:, :, 2:-2, 2:-2]
    # use only the training split so the test set cannot influence the targets
    class_means = []
    for label in range(10):
        examples = images[y == label]
        class_means.append(examples.mean(dim=0))

    means = torch.stack(class_means)
    if not torch.isfinite(means).all():
        raise ValueError('Each class needs finite training images')

    # resize each average to match the 84 features from F6
    small = interpolate(means, size=(12, 7), mode='area')
    vectors = small.flatten(1)
    if dataset == 'mnist':
        # compare pixels with the mean of their own digit
        threshold = vectors.mean(dim=1, keepdim=True)
    elif dataset == 'oracle':
        # compare each location across classes to avoid duplicate Oracle targets
        threshold = vectors.mean(dim=0, keepdim=True)
    else:
        raise ValueError(f'Unknown dataset: {dataset}')
    ink = vectors > threshold
    codes = ink.float() * 2 - 1

    # each row must contain both signs and identify a different class
    repeated = codes.unique(dim=0).size(0) != 10
    blank = (codes.sum(dim=1).abs() == 84).any()
    if repeated or blank:
        raise ValueError('Expected ten distinct nonblank RBF targets')
    return codes
