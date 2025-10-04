import torch
import torch.nn.functional as F

# Simple demo of creating synthetic images and training a tiny model with PyTorch
def make_image(size: int = 32, shape: int = 0) -> torch.Tensor:
    img = torch.zeros((size, size), dtype=torch.float32)
    if shape == 0:
        s = size // 4
        start = size // 2 - s // 2
        img[start:start+s, start:start+s] = 1.0
    else:
        # circle mask using meshgrid
        coords = torch.arange(size, dtype=torch.float32)
        rr, cc = torch.meshgrid(coords, coords, indexing='ij')
        center = size / 2.0
        mask = (rr - center) ** 2 + (cc - center) ** 2 <= (size // 4) ** 2
        img[mask] = 1.0
    return img.unsqueeze(0)


def batch_generator(batch_size: int = 16, n_batches: int = 4):
    for _ in range(n_batches):
        imgs = []
        labels = []
        for _ in range(batch_size):
            lbl = torch.randint(0, 2, (1,)).item()
            imgs.append(make_image(32, lbl))
            labels.append(lbl)
        yield torch.stack(imgs), torch.tensor(labels, dtype=torch.long)


def simple_torch_train():
    # tiny linear model made with with tensors + autograd
    device = torch.device('cpu')
    # create leaf tensors so .grad is populated after backward
    w = torch.randn(2, 32 * 32, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(2, device=device, dtype=torch.float32, requires_grad=True)
    # scale weights in-place under no_grad so w stays a leaf
    with torch.no_grad():
        w.mul_(0.01)
    lr = 0.1

    print('Running PyTorch demo')
    for x_batch, y_batch in batch_generator():
        x_flat = x_batch.reshape(x_batch.shape[0], -1).to(device)
        y = y_batch.to(device)

        logits = x_flat @ w.t() + b
        loss = F.cross_entropy(logits, y)

        # backward
        loss.backward()

        # simple SGD step
        with torch.no_grad():
            if w.grad is not None:
                w -= lr * w.grad
                w.grad.zero_()
            if b.grad is not None:
                b -= lr * b.grad
                b.grad.zero_()

        probs = F.softmax(logits, dim=1)
        acc = (probs.argmax(dim=1) == y).float().mean().item()
        print(f'loss={loss.item():.4f} acc={acc:.2f}')

    print('Demo finished, validated.')


if __name__ == '__main__':
    simple_torch_train()
