import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torchvision.datasets import CIFAR100
from torchvision import transforms
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, AutoAugment, ToTensor, Normalize
import wandb
from train_noniid_cifarnet import WideResNet  # WRN-28-10 definition

# ----------------------------
# Config
# ----------------------------
NUM_EXPERTS = 4
FEATURE_DIM = 640
HIDDEN_DIM = 256
ALPHA_DIM = 768
NUM_CLASSES = 100
DROPOUT_P = 0.7
BATCH_SIZE = 128
EPOCHS = 150
PATIENCE = 10
MIN_EPOCHS = 20
TRAIN_SIZE = 50000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_DIR = "./checkpoints_noniid"
OUTPUTS_DIR = "./outputs_noniid"
CACHED_TRAIN = "./cached_fusion/train_features_noniid.pt"
CACHED_TEST = "./cached_fusion/test_features_noniid.pt"
os.makedirs("./cached_fusion", exist_ok=True)

# ----------------------------
# Adaptor Model
# ----------------------------
class MoEAdaptor(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim, alpha_dim, num_classes, dropout_p=0.3):
        super().__init__()
        self.norms = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, alpha_dim),  # allow projection
                nn.ReLU()
            )
            for _ in range(num_experts)
        ])
        self.alphas = nn.ParameterList([
            nn.Parameter(torch.ones(alpha_dim)) for _ in range(num_experts)
        ])
        self.mlp = nn.Sequential(
            nn.Linear(alpha_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, expert_inputs):
        fused = None
        for i, x in enumerate(expert_inputs):
            proj = self.norms[i](x)
            gate = torch.sigmoid(self.alphas[i])
            weighted = proj * gate
            fused = weighted if fused is None else fused * weighted  # multiplicative fusion
        return self.mlp(fused)


# ----------------------------
# Dataset
# ----------------------------
class FusionDataset(Dataset):
    def __init__(self, expert_feature_list, labels):
        self.samples = list(zip(*expert_feature_list))
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

# ----------------------------
# Load or Cache Outputs
# ----------------------------
def load_or_cache_outputs(split='train'):
    cached_file = CACHED_TRAIN if split == 'train' else CACHED_TEST
    if os.path.exists(cached_file):
        print(f"📦 Loading cached {split} features from {cached_file}")
        data = torch.load(cached_file)
        return data["features"], data["labels"]

    print(f"🚀 Generating and caching {split} expert features...")
    features_list, labels = [], None
    for i in range(NUM_EXPERTS):
        path = os.path.join(OUTPUTS_DIR, f"outputs_noniid_{i}_{split}.pt")
        if not os.path.exists(path):
            generate_and_save_outputs_for_expert(i, split)

        data = torch.load(path)
        feats = data["features"][:TRAIN_SIZE] if split == 'train' else data["features"]
        features_list.append(feats)
        if labels is None:
            labels = data["labels"][:TRAIN_SIZE] if split == 'train' else data["labels"]

    torch.save({"features": features_list, "labels": labels}, cached_file)
    return features_list, labels

# ----------------------------
# Generate Expert Outputs
# ----------------------------
def generate_and_save_outputs_for_expert(i, split):
    transform_train = Compose([
        RandomCrop(32, padding=4),
        RandomHorizontalFlip(),
        AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
        ToTensor(),
        Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    transform_test = Compose([
        ToTensor(),
        Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    is_train = (split == 'train')
    transform = transform_train if is_train else transform_test
    dataset = CIFAR100(root="./data", train=is_train, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = WideResNet(depth=28, widen_factor=10, num_classes=25, drop_rate=0.3)
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f"best_wrn_expert_non_iid{i}.pth")))
    model = model.to(DEVICE).eval()

    all_features, all_logits, all_labels = [], [], []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=f"Expert {i} inference [{split}]"):
            inputs = inputs.to(DEVICE)
            features, logits = model(inputs)
            all_features.append(features.cpu())
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    torch.save({
        "features": torch.cat(all_features),
        "logits": torch.cat(all_logits),
        "labels": torch.cat(all_labels)
    }, os.path.join(OUTPUTS_DIR, f"outputs_noniid_{i}_{split}.pt"))

# ----------------------------
# Train Loop
# ----------------------------
def train_adaptor():
    train_feats, train_labels = load_or_cache_outputs('train')
    test_feats, test_labels = load_or_cache_outputs('test')

    print(f"✅ Loaded {len(train_labels)} train and {len(test_labels)} test samples (Non-IID FEATURES)")

    train_dataset = FusionDataset(train_feats, train_labels)
    test_dataset = FusionDataset(test_feats, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MoEAdaptor(FEATURE_DIM, NUM_EXPERTS, HIDDEN_DIM, ALPHA_DIM, NUM_CLASSES, DROPOUT_P).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    wandb.init(project="PuGA", name="fusion_noniid_feature", config={
        "fusion": "multiplicative",
        "setup": "non-iid",
        "input_dim": FEATURE_DIM,
        "experts": NUM_EXPERTS,
        "mode": "features"
    })

    best_acc = 0.0
    best_epoch = -1
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for expert_inputs, targets in tqdm(train_loader, desc=f"[Epoch {epoch+1}]"):
            expert_inputs = [x.to(DEVICE) for x in expert_inputs]
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(expert_inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * targets.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)

        train_acc = 100. * correct / total
        train_loss = total_loss / total

        # --- Evaluation ---
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for expert_inputs, targets in test_loader:
                expert_inputs = [x.to(DEVICE) for x in expert_inputs]
                targets = targets.to(DEVICE)
                outputs = model(expert_inputs)
                _, preds = outputs.max(1)
                test_correct += preds.eq(targets).sum().item()
                test_total += targets.size(0)

        test_acc = 100. * test_correct / test_total
        print(f"✅ Epoch {epoch+1}: Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")

        wandb.log({
            "epoch": epoch + 1,
            "train_acc": train_acc,
            "train_loss": train_loss,
            "test_acc": test_acc
        })

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), f"./mul_fusion_noniid_feature.pth")
        else:
            epochs_no_improve += 1

        if epoch + 1 >= MIN_EPOCHS and epochs_no_improve >= PATIENCE:
            print(f"⛔ Early stopping at epoch {epoch+1}")
            break

    print(f"🏁 Best Test Accuracy: {best_acc:.2f}% at epoch {best_epoch}")
    wandb.finish()

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    train_adaptor()
