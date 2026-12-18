import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torchvision.datasets import CIFAR100
from torchvision import transforms
import wandb
from train_noniid_cifarnet import WideResNet  # WRN-28-10 definition
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, AutoAugment, ToTensor, Normalize
# ----------------------------
# Config
# ----------------------------
NUM_EXPERTS = 4
NUM_CLASSES = 100
PER_EXPERT_CLASSES = 25
INPUT_DIM = NUM_CLASSES
HIDDEN_DIM = 512
DROPOUT_P = 0.5
BATCH_SIZE = 128
EPOCHS = 150
PATIENCE = 10
MIN_EPOCHS = 1000
TRAIN_SIZE = 20000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_DIR = "./checkpoints_noniid"
OUTPUTS_DIR = "./outputs_noniid"
os.makedirs("./outputs_noniid", exist_ok=True)
CACHED_TRAIN = "./cached_fusion/train_logits_noniid.pt"
CACHED_TEST = "./cached_fusion/test_logits_noniid.pt"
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
# Dataset
# ----------------------------
class FusionDataset(Dataset):
    def __init__(self, expert_logits_list, labels):
        self.samples = list(zip(*expert_logits_list))
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

# ----------------------------
# Expand expert logits to full class space
# ----------------------------
def expand_logits_to_100(logits_25, class_range):
    logits_100 = torch.full((logits_25.size(0), NUM_CLASSES), fill_value=-1e9)
    logits_100[:, class_range] = logits_25
    return logits_100

# ----------------------------
# Class map: expert i handles class i*25 to (i+1)*25 - 1
# ----------------------------
def get_class_range(expert_id):
    start = expert_id * PER_EXPERT_CLASSES
    return list(range(start, start + PER_EXPERT_CLASSES))

# ----------------------------
# Load or Cache Expert Outputs
# ----------------------------
def load_or_cache_outputs(split='train'):
    cached_file = CACHED_TRAIN if split == 'train' else CACHED_TEST
    if os.path.exists(cached_file):
        print(f"📦 Loading cached {split} data from {cached_file}")
        data = torch.load(cached_file)
        return data["logits"], data["labels"]

    print(f"🚀 Generating and caching {split} non-IID expert outputs...")
    logits_list, labels = [], None
    for i in range(NUM_EXPERTS):
        path = os.path.join(OUTPUTS_DIR, f"outputs_noniid_{i}_{split}.pt")
        if not os.path.exists(path):
            generate_and_save_outputs_for_expert(i, split)

        data = torch.load(path)
        raw_logits = data["logits"][:TRAIN_SIZE] if split == 'train' else data["logits"]
        class_range = get_class_range(i)
        expanded = expand_logits_to_100(raw_logits, class_range)
        logits_list.append(expanded)

        if labels is None:
            labels = data["labels"][:TRAIN_SIZE] if split == 'train' else data["labels"]

    torch.save({"logits": logits_list, "labels": labels}, cached_file)
    return logits_list, labels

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

    all_logits, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=f"Expert {i} inference [{split}]"):
            inputs = inputs.to(DEVICE)
            _, logits = model(inputs)
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    torch.save({
        "logits": torch.cat(all_logits),
        "labels": torch.cat(all_labels)
    }, os.path.join(OUTPUTS_DIR, f"outputs_noniid_{i}_{split}.pt"))


# ----------------------------
# Train Loop
# ----------------------------
def train_adaptor():
    train_logits, train_labels = load_or_cache_outputs('train')
    test_logits, test_labels = load_or_cache_outputs('test')

    print(f"✅ Loaded {len(train_labels)} train and {len(test_labels)} test samples (Non-IID)")

    train_dataset = FusionDataset(train_logits, train_labels)
    test_dataset = FusionDataset(test_logits, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MoEAdaptor(INPUT_DIM, NUM_EXPERTS, HIDDEN_DIM, NUM_CLASSES, DROPOUT_P).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    wandb.init(project="PuGA", name="fusion_noniid_logit", config={
        "fusion": "multiplicative",
        "setup": "non-iid",
        "input_dim": INPUT_DIM,
        "experts": NUM_EXPERTS,
        "train_size": TRAIN_SIZE
    })

    best_acc = 0.0
    best_epoch = -1
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for expert_inputs, targets in tqdm(train_loader, desc=f"[Epoch {epoch+1}]"):
            expert_inputs = [x.to(DEVICE) for x in expert_inputs]
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(expert_inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * targets.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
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
            torch.save(model.state_dict(), "./mul_fusion_noniid_logit.pth")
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
