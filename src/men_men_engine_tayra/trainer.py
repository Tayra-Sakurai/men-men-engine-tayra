"""Model training module."""
import torch
from torch import nn
from torch.utils.data import DataLoader


def train_loop(
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    """Per epoch training loop function.

    Parameters
    ----------
    model : nn.Module
        The model.
    loss_fn : A valid loss function
        The loss function.
    optimizer : Optimizer
        The optimizer.
    dataloader : DataLoader
        The data loader.
    """
    model.train(True)
    running_loss: float = 0
    last_loss: float = 0

    for batch_n, (x, y) in enumerate(dataloader):
        optimizer.zero_grad()

        pred = model(x)

        loss = loss_fn(pred, y)
        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if ((batch_n >> 7) << 7) == batch_n:
            last_loss = running_loss / 128
            print(f'batch: {batch_n + 1}, loss: {last_loss}')


def train(
    model: nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    epochs: int = 10,
    learning_rate: float = 1e-3
) -> None:
    """Trains the module.

    Parameters
    ----------
    model : nn.Module
        The model.
    dataloader : DataLoader
        The loader.
    epochs : int, default=10
        The number of epochs.
    learning_rate : float, default=1e-3
        The learning rate.
    """
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for t in range(epochs):
        print(f'Epoch {t+1}===============================')
        train_loop(model, loss_fn, optimizer, dataloader)
