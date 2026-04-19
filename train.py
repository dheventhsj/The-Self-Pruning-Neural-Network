import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import matplotlib.pyplot as plt

from network import PrunableNet
from model import PrunableLinear
from utils import compute_sparsity_loss, compute_sparsity


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])


def plot_gate_distribution(model):
    all_gates = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.log_alpha).detach().cpu().numpy()
            all_gates.extend(gates.flatten())

    plt.hist(all_gates, bins=50)
    plt.title("Gate Distribution")
    plt.savefig("gate_distribution.png")


def train(lambda_sparse):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=128)

    model = PrunableNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 20

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            cls_loss = F.cross_entropy(outputs, labels)
            sp_loss = compute_sparsity_loss(model)

            loss = cls_loss + lambda_sparse * sp_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    # evaluation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    sparsity = compute_sparsity(model)

    print(f"\nTest Accuracy: {acc:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%")

    plot_gate_distribution(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda_sparse", type=float, default=1e-3)
    args = parser.parse_args()

    train(args.lambda_sparse)