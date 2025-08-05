print("Test")
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR100
import torchvision.transforms as transforms
from tqdm import tqdm
import wandb
from train_iid_cifarnet import WideResNet  # ← your WRN-28-10 definition

# ----------------------------
# Config
# ----------------------------
NUM_EXPERTS = 4
INPUT_DIM = 100
HIDDEN_DIM = 512
NUM_CLASSES = 100
DROPOUT_P = 0.3
BATCH_SIZE = 128
EPOCHS = 50
PATIENCE = 10
MIN_EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_SIZE = 20000
CHECKPOINT_DIR = "./checkpoints_iid"
OUTPUTS_DIR = "./outputs_iid"
CACHED_TRAIN = "./cached_fusion/train_logits.pt"
CACHED_TEST = "./cached_fusion/test_logits.pt"
os.makedirs("./cached_fusion", exist_ok=True)

# ----------------------------
# Transforms
# ----------------------------
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])

# ----------------------------
# Adaptor Model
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
            nn.Linear(hidden_dim, num_classes)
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
# Fusion Dataset
# ----------------------------
class FusionDataset(Dataset):
    def __init__(self, expert_logits_list, labels):
        self.logits = list(zip(*expert_logits_list))
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        inputs = self.logits[idx]  # already a tuple of expert outputs
        return inputs, self.labels[idx]

# ----------------------------
# Generate and Save Expert Outputs
# ----------------------------
def generate_and_save_outputs_for_expert(i, split):
    print(f"🔍 Generating outputs for Expert {i} [{split}]...")

    is_train = (split == 'train')
    transform = transform_train if is_train else transform_test
    dataset = CIFAR100(root="./data", train=is_train, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = WideResNet(depth=28, widen_factor=10, num_classes=100, drop_rate=0.3)
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f"best_wrn_expert_{i}.pth")))
    model = model.to(DEVICE).eval()

    all_logits, all_features, all_labels = [], [], []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=f"Expert {i} inference [{split}]"):
            inputs = inputs.to(DEVICE)
            features, logits = model(inputs)
            all_logits.append(logits.cpu())
            all_features.append(features.cpu())  # <- include this
            all_labels.append(labels)


    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    torch.save({
    "logits": torch.cat(all_logits),
    "features": torch.cat(all_features),
    "labels": torch.cat(all_labels)
    }, os.path.join(OUTPUTS_DIR, f"outputs_iid_{i}_{split}.pt"))


# ----------------------------
# Load or Cache Expert Outputs
# ----------------------------
def load_or_cache_outputs(split='train'):
    cached_file = CACHED_TRAIN if split == 'train' else CACHED_TEST
    if os.path.exists(cached_file):
        print(f"📦 Loading cached {split} data from {cached_file}")
        data = torch.load(cached_file)
        return data["logits"], data["labels"]

    print(f"🚀 Generating and caching {split} expert outputs...")
    for i in range(NUM_EXPERTS):
        file = os.path.join(OUTPUTS_DIR, f"outputs_iid_{i}_{split}.pt")
        if not os.path.exists(file):
            generate_and_save_outputs_for_expert(i, split)

    logits_list, labels = [], None
    for i in range(NUM_EXPERTS):
        saved = torch.load(os.path.join(OUTPUTS_DIR, f"outputs_iid_{i}_{split}.pt"))
        logits = saved["logits"][:TRAIN_SIZE] if split == 'train' else saved["logits"]
        logits_list.append(logits)
        if labels is None:
            labels = saved["labels"][:TRAIN_SIZE] if split == 'train' else saved["labels"]

    torch.save({"logits": logits_list, "labels": labels}, cached_file)
    return logits_list, labels

# ----------------------------
# Train Fusion Model
# ----------------------------
def train_adaptor():
    train_logits, train_labels = load_or_cache_outputs('train')
    test_logits, test_labels = load_or_cache_outputs('test')

    print(f"✅ Loaded {len(train_labels)} train and {len(test_labels)} test samples.")

    train_dataset = FusionDataset(train_logits, train_labels)
    test_dataset = FusionDataset(test_logits, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MoEAdaptor(INPUT_DIM, NUM_EXPERTS, HIDDEN_DIM, NUM_CLASSES, DROPOUT_P).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    wandb.init(project="PuGA", name="fusion_iid_adaptor", config={
        "fusion": "multiplicative",
        "input_dim": INPUT_DIM,
        "experts": NUM_EXPERTS,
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
            torch.save(model.state_dict(), "./mul_fusion_iid_logit.pth")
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
