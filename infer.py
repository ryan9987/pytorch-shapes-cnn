import torch
from model import SmallCNN
from dataset import get_dataloaders


def main():
    device = torch.device('cpu')
    model = SmallCNN()
    try:
        model.load_state_dict(torch.load('best.pth', map_location=device))
        print('Loaded best.pth')
    except Exception:
        print('No checkpoint found, using random weights')

    model = model.to(device)
    train_loader, val_loader = get_dataloaders(batch_size=16)

    model.eval()
    x, y = next(iter(val_loader))
    with torch.no_grad():
        out = model(x)
        preds = out.argmax(dim=1)
    print('Ground truth:', y.tolist()[:8])
    print('Preds:       ', preds.tolist()[:8])


if __name__ == '__main__':
    main()
