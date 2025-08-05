import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR100
import torchvision.transforms as transforms
from tqdm import tqdm
import wandb
from train_iid_cifarnet import WideResNet  # make sure this imports your WRN-28-10
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, AutoAugment, ToTensor, Normalize
# ----------------------------
# Config
# ----------------------------
NUM_EXPERTS = 4
FUSION_MODE = "features"  # "logits" or "features"
FEATURE_DIM = 640
LOGIT_DIM = 100
INPUT_DIM = FEATURE_DIM if FUSION_MODE == "features" else LOGIT_DIM
HIDDEN_DIM = 320
NUM_CLASSES = 100
DROPOUT_P = 0.7
BATCH_SIZE = 128
EPOCHS = 200
PATIENCE = 20
MIN_EPOCHS = 40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_SIZE = 50000
CHECKPOINT_DIR = "./checkpoints_iid"
OUTPUTS_DIR = "./outputs_iid"
CACHED_TRAIN = f"./cached_fusion/train_{FUSION_MODE}.pt"
CACHED_TEST = f"./cached_fusion/test_{FUSION_MODE}.pt"
os.makedirs("./cached_fusion", exist_ok=True)

# ----------------------------
# Fusion Model
# ----------------------------
class MoEAdaptor(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim, num_classes, dropout_p=0.3):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(input_dim) for _ in range(num_experts)])
        self.alphas = nn.ParameterList([nn.Parameter(torch.ones(input_dim)) for _ in range(num_experts)])
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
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
            normed = self.norms[i](x)
            gate = torch.sigmoid(self.alphas[i])
            weighted = normed * gate
            fused = weighted if fused is None else fused * weighted
        return self.mlp(fused)

# ----------------------------
# Dataset
# ----------------------------
class FusionDataset(Dataset):
    def __init__(self, expert_tensor_list, labels):
        self.samples = list(zip(*expert_tensor_list))  # shape: [N][num_experts][input_dim]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

# ----------------------------
# Load or Cache Expert Outputs
# ----------------------------
def generate_and_save_outputs_for_expert(i, split):
    print(f"🔍 Generating outputs for Expert {i} [{split}]...")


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
    
    transform = transform_train if split == 'train' else transform_test
    dataset = CIFAR100(root="./data", train=(split == 'train'), download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)

    model = WideResNet(depth=28, widen_factor=10, num_classes=100, drop_rate=0.3)
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f"best_wrn_expert_{i}.pth")))
    model = model.to(DEVICE).eval()

    all_features, all_logits, all_labels = [], [], []

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc=f"Expert {i} inference [{split}]"):
            x = x.to(DEVICE)
            features, logits = model(x)
            all_features.append(features.cpu())
            all_logits.append(logits.cpu())
            all_labels.append(y)

    torch.save({
        "features": torch.cat(all_features),
        "logits": torch.cat(all_logits),
        "labels": torch.cat(all_labels)
    }, os.path.join(OUTPUTS_DIR, f"outputs_iid_{i}_{split}.pt"))


def load_or_cache_outputs(split='train'):
    cached_file = CACHED_TRAIN if split == 'train' else CACHED_TEST
    if os.path.exists(cached_file):
        print(f"📦 Loading cached {split} data from {cached_file}")
        data = torch.load(cached_file)
        return data["inputs"], data["labels"]

    print(f"🚀 Generating and caching {split} expert outputs...")
    inputs_list, labels = [], None
    for i in range(NUM_EXPERTS):
        file = os.path.join(OUTPUTS_DIR, f"outputs_iid_{i}_{split}.pt")
        if not os.path.exists(file):
            generate_and_save_outputs_for_expert(i, split)  # 👈 auto-generate file

        saved = torch.load(file)
        tensor = saved[FUSION_MODE][:TRAIN_SIZE] if split == 'train' else saved[FUSION_MODE]
        inputs_list.append(tensor)
        if labels is None:
            labels = saved["labels"][:TRAIN_SIZE] if split == 'train' else saved["labels"]

    torch.save({"inputs": inputs_list, "labels": labels}, cached_file)
    return inputs_list, labels


# ----------------------------
# Train Fusion Adaptor
# ----------------------------
def train_adaptor():
    train_inputs, train_labels = load_or_cache_outputs("train")
    test_inputs, test_labels = load_or_cache_outputs("test")

    print(f"✅ Loaded {len(train_labels)} train and {len(test_labels)} test samples [{FUSION_MODE}]")

    train_dataset = FusionDataset(train_inputs, train_labels)
    test_dataset = FusionDataset(test_inputs, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MoEAdaptor(INPUT_DIM, NUM_EXPERTS, HIDDEN_DIM, NUM_CLASSES, DROPOUT_P).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    wandb.init(project="PuGA", name=f"fusion_iid_{FUSION_MODE}", config={
        "fusion": "multiplicative",
        "input_dim": INPUT_DIM,
        "experts": NUM_EXPERTS,
        "mode": FUSION_MODE,
        "train_size": TRAIN_SIZE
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
            "test_acc": test_acc,
        })

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), f"./mul_fusion_iid_{FUSION_MODE}.pth")
        else:
            epochs_no_improve += 1

        if epoch + 1 >= MIN_EPOCHS and epochs_no_improve >= PATIENCE:
            print(f"⛔ Early stopping at epoch {epoch+1} — no improvement for {PATIENCE} epochs.")
            break

    print(f"🏁 Best Test Accuracy: {best_acc:.2f}% at epoch {best_epoch}")
    wandb.finish()

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    train_adaptor()
