import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda import is_available
from tqdm import tqdm

from dataset import get_dataloaders
from model import SmallCNN, count_params


def train_epoch(model, loader, opt, loss_fn, device):
    model.train()
    running = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()

        running += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    return running / total, correct / total


def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    running = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = loss_fn(out, y)

            running += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)

    return running / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device('cuda' if is_available() else 'cpu')
    train_loader, val_loader = get_dataloaders(batch_size=args.batch)

    model = SmallCNN()
    print('Trainable params:', count_params(model))
    model = model.to(device)

    opt = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, opt, loss_fn, device)
        val_loss, val_acc = eval_epoch(model, val_loader, loss_fn, device)
        print(f'Epoch {epoch}: train_loss={train_loss:.4f} acc={train_acc:.4f}  val_loss={val_loss:.4f} acc={val_acc:.4f}')

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best.pth')


if __name__ == '__main__':
    main()
