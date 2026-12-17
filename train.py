# train the SGD baseline or compare activation and pooling choices with Adam
# select the winning settings on MNIST and reuse them on Oracle-MNIST
# each final fit starts from new weights and saves results for the notebook

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from skorch import NeuralNetClassifier
from torch.utils.data import DataLoader, TensorDataset

from data import load, make_prototypes
from lenet import LeNet, activations

out = Path('results')
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# keep the published global learning rates for the 20 baseline epochs
rates = [0.0005] * 2 + [0.0002] * 3 + [0.0001] * 3 + [0.00005] * 4 + [0.00001] * 8


def modern(**options):
    # skorch gives the PyTorch model a scikit-learn interface for GridSearchCV
    # disable the internal split because GridSearchCV supplies each validation fold
    return NeuralNetClassifier(
        LeNet,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=torch.optim.Adam,
        lr=0.001,
        batch_size=128,
        max_epochs=10,
        train_split=None,
        iterator_train__shuffle=True,
        device=device,
        verbose=0,
        **options
    )


def search():
    # compare all 12 combinations on the same three MNIST folds
    # the module__ prefix passes each setting to the LeNet constructor
    x, y = load('mnist')
    grid = {
        'module__activation': list(activations),
        'module__pooling': ['learned', 'avg', 'max']
    }
    folds = StratifiedKFold(3, shuffle=True, random_state=42)
    cv = GridSearchCV(
        modern(),
        grid,
        cv=folds,
        scoring='accuracy',
        refit=False,
        error_score='raise',
        verbose=2,
        n_jobs=1
    )
    cv.fit(x.numpy(), y.numpy())
    pd.DataFrame(cv.cv_results_).to_csv(out / 'search.csv', index=False)
    (out / 'best.json').write_text(json.dumps(cv.best_params_, indent=2))


def add_rejection_score(scores):
    # equation 9 from the paper adds a background term to the loss denominator
    # the fixed score of -10 is used only during training
    reject = scores.new_full((len(scores), 1), -10.)
    return torch.cat([scores, reject], dim=1)


def train_baseline(x, y, prefix, name):
    # the command name original refers to the architecture
    # this baseline uses automatic prototypes and plain SGD
    targets = make_prototypes(x, y, name)
    np.save(out / f'{prefix}_targets.npy', targets.numpy())
    model = LeNet(prototypes=targets)
    optimizer = torch.optim.SGD(model.parameters(), lr=rates[0])

    # reuse one shuffled order for all epochs and update after every image
    order = torch.randperm(len(x))
    loader = DataLoader(TensorDataset(x, y), batch_size=1, sampler=order.tolist())
    history = []
    for epoch, rate in enumerate(rates, 1):
        optimizer.param_groups[0]['lr'] = rate
        total_loss = 0
        correct = 0

        for image, label in loader:
            scores = model(image)
            logits = add_rejection_score(scores)
            loss = torch.nn.functional.cross_entropy(logits, label)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += int(scores.argmax() == label.item())

        # save progress after each pass through the training set
        history.append({
            'epoch': epoch,
            'lr': rate,
            'train_loss': total_loss / len(y),
            'train_acc': correct / len(y)
        })
        print(history[-1], flush=True)
        pd.DataFrame(history).to_csv(out / f'{prefix}_history.csv', index=False)
        torch.save(model.state_dict(), out / f'{prefix}.pt')
    return model


def curves():
    # rerun the control and winner on the first training fold for diagnostics
    from skorch.dataset import Dataset
    from skorch.helper import predefined_split
    from skorch.callbacks import EpochScoring

    x, y = load('mnist')
    folds = StratifiedKFold(3, shuffle=True, random_state=42)
    train, valid = next(folds.split(x, y))
    validation = Dataset(x[valid], y[valid])
    best = json.loads((out / 'best.json').read_text())
    for name, options in [('control', {}), ('best', best)]:
        torch.manual_seed(42)
        net = modern(**options)
        score = EpochScoring('accuracy', on_train=True, name='train_acc', lower_is_better=False)
        net.set_params(train_split=predefined_split(validation), callbacks=[score])
        net.fit(x[train].numpy(), y[train].numpy())
        columns = ['epoch', 'train_loss', 'valid_loss', 'train_acc', 'valid_acc']
        history = pd.DataFrame(net.history.to_list())
        history[columns].to_csv(out / f'{name}_fold1.csv', index=False)


@torch.no_grad()
def predict(model, images):
    # use small batches so all intermediate feature maps fit in memory
    predictions = []
    for batch in images.split(256):
        scores = model(batch)
        predictions.append(scores.argmax(dim=1))
    return torch.cat(predictions)


def run(name, variant):
    # fit on the full training set before loading any test images
    prefix = f'{name}_{variant}'
    x, y = load(name)
    start = time.perf_counter()
    options = {}
    if variant == 'original':
        model = train_baseline(x, y, prefix, name)
    else:
        # the control uses scaled tanh and learned subsampling by default
        if variant == 'best':
            options = json.loads((out / 'best.json').read_text())
        net = modern(**options)
        net.fit(x.numpy(), y.numpy())
        model = net.module_.cpu()
        history = pd.DataFrame(net.history.to_list())
        columns = ['epoch', 'train_loss', 'dur']
        history[columns].to_csv(out / f'{prefix}_history.csv', index=False)

    seconds = time.perf_counter() - start
    torch.save(model.state_dict(), out / f'{prefix}.pt')
    model.eval()
    train_predictions = predict(model, x)
    train_acc = (train_predictions == y).float().mean().item()
    evaluate(model, name, variant, train_acc, seconds, options)


def evaluate(model, name, variant, train_acc, seconds, options):
    # keep test metrics separate from the validation scores used for selection
    prefix = f'{name}_{variant}'
    test, truth = load(name, train=False)
    pred = predict(model, test).numpy()
    acc = accuracy_score(truth, pred)

    # exclude the 25 unused weights for every masked C3 connection
    total = sum(parameter.numel() for parameter in model.parameters())
    unused = int((model.mask == 0).sum()) * 25
    metrics = {
        'dataset': name,
        'variant': variant,
        'train_accuracy': train_acc,
        'optimizer': 'SGD' if variant == 'original' else 'Adam',
        'accuracy': acc,
        'error': 1 - acc,
        'macro_f1': f1_score(truth, pred, average='macro'),
        'seconds': seconds,
        'parameters': total - unused
    }
    metrics.update(options)
    print(metrics)
    (out / f'{prefix}_metrics.json').write_text(json.dumps(metrics, indent=2))
    np.save(out / f'{prefix}_confusion.npy', confusion_matrix(truth, pred))
    predictions = pd.DataFrame({'actual': truth.numpy(), 'predicted': pred})
    predictions.to_csv(out / f'{prefix}_predictions.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['original', 'search', 'control', 'best', 'curves'])
    parser.add_argument('--dataset', choices=['mnist', 'oracle'], default='mnist')
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    out.mkdir(exist_ok=True)
    if args.variant in ('search', 'curves'):
        if args.dataset != 'mnist':
            parser.error('Select the architecture on MNIST only')
        if args.variant == 'search':
            search()
        else:
            curves()
    else:
        run(args.dataset, args.variant)
