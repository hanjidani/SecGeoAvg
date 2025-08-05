import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import wandb
import numpy as np
import os 
from PIL import Image

# ====================================================
# WideResNet-28-10 (same as before, 25-class output)
# ====================================================
class BasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.drop_rate = drop_rate
        self.equal_in_out = (in_planes == out_planes)
        self.conv_shortcut = None
        if not self.equal_in_out:
            self.conv_shortcut = nn.Conv2d(in_planes, out_planes, 1, stride=stride, bias=False)

    def forward(self, x):
        shortcut = x if self.equal_in_out else self.conv_shortcut(x)
        out = self.relu1(self.bn1(x))
        out = self.conv1(out)
        out = self.relu2(self.bn2(out))
        if self.drop_rate > 0:
            out = nn.functional.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(out)
        return out + shortcut

class NetworkBlock(nn.Module):
    def __init__(self, num_layers, in_planes, out_planes, block, stride, drop_rate):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(block(in_planes if i == 0 else out_planes,
                                out_planes,
                                stride if i == 0 else 1,
                                drop_rate))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class WideResNet(nn.Module):
    def __init__(self, depth, widen_factor=10, num_classes=25, drop_rate=0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        k = widen_factor
        channels = [16, 16*k, 32*k, 64*k]

        self.conv1 = nn.Conv2d(3, channels[0], kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.block1 = NetworkBlock(n, channels[0], channels[1], BasicBlock, stride=1, drop_rate=drop_rate)
        self.block2 = NetworkBlock(n, channels[1], channels[2], BasicBlock, stride=2, drop_rate=drop_rate)
        self.block3 = NetworkBlock(n, channels[2], channels[3], BasicBlock, stride=2, drop_rate=drop_rate)
        self.bn1 = nn.BatchNorm2d(channels[3])
        self.relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels[3], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        features = out
        logits = self.fc(features)
        return features, logits

# ====================================================
# Custom Subset Dataset with Remapped Labels
# ====================================================
class SubsetRemapped(Dataset):
    def __init__(self, dataset, class_indices, class_to_new_label, transform):
        self.samples = [(x, class_to_new_label[y])
                        for x, y in zip(dataset.data, dataset.targets)
                        if y in class_indices]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        img = Image.fromarray(img)            # ← Convert numpy to PIL
        img = self.transform(img)
        return img, label

# ====================================================
# Config
# ====================================================
BATCH_SIZE = 128
EPOCHS = 200
LR = 0.1
WEIGHT_DECAY = 5e-4
MOMENTUM = 0.9
DROP_RATE = 0.3
LABEL_SMOOTHING = 0.1
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CHECKPOINT_DIR = "./checkpoints_non_iid"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
# ====================================================
# Data Transforms
# ====================================================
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

# Global testset
testset_full = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)

# ====================================================
# Training Function
# ====================================================
def train_noniid_expert(trainset, testset, expert_id, class_range):
    model = WideResNet(depth=28, widen_factor=10, num_classes=25, drop_rate=DROP_RATE).to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    wandb.init(project="PuGA", name=f"wrn_non_iid_{expert_id}", config={
        "expert_id": expert_id,
        "classes": list(class_range),
        "output_dim": 25,
        "dropout": DROP_RATE,
        "dataset": "CIFAR-100",
        "split": "Non-IID"
    })

    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    best_test_acc = 0.0
    best_train_acc = 0.0
    best_epoch = -1
    epochs_no_improve = 0
    patience = 10
    min_epochs = 30

    # best_features, best_logits, best_labels = [], [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        pbar = tqdm(trainloader, desc=f"[Expert {expert_id}] Epoch {epoch+1}/{EPOCHS}")
        
        for inputs, targets in pbar:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            _, outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item() * targets.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
            pbar.set_postfix(loss=loss.item(), acc=100.*correct/total)

        train_acc = 100.*correct/total
        train_loss = total_loss / total
        scheduler.step()

        if train_acc > best_train_acc:
            best_train_acc = train_acc

        # --- Evaluation ---
        model.eval()
        test_loss, correct, total = 0, 0, 0
        # all_logits, all_features, all_labels = [], [], []

        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                features, logits = model(inputs)
                loss = criterion(logits, targets)

                test_loss += loss.item() * targets.size(0)
                _, predicted = logits.max(1)
                correct += predicted.eq(targets).sum().item()
                total += targets.size(0)

                # all_logits.append(logits.cpu())
                # all_features.append(features.cpu())
                # all_labels.append(targets.cpu())

        test_acc = 100.*correct/total
        test_loss /= total
        print(f"✅ Epoch {epoch+1}: Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")

        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "lr": scheduler.get_last_lr()[0]
        })

        # Save best model & outputs
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f"best_wrn_expert_non_iid{expert_id}.pth"))
            # best_features = all_features
            # best_logits = all_logits
            # best_labels = all_labels
        else:
            epochs_no_improve += 1

        # Early stopping
        if epoch + 1 >= min_epochs and epochs_no_improve >= patience:
            print(f"⛔ Early stopping at epoch {epoch+1}: no improvement for {patience} epochs.")
            break

    # Final Summary
    print(f"🏁 Expert {expert_id} finished.")
    print(f"📈 Best Test Accuracy: {best_test_acc:.2f}% at Epoch {best_epoch}")
    print(f"🧠 Best Train Accuracy: {best_train_acc:.2f}%")

    wandb.log({
        "best_test_acc": best_test_acc,
        "best_train_acc": best_train_acc,
        "best_epoch": best_epoch
    })

    # Save best outputs
    # torch.save({
    #     "features": torch.cat(best_features),
    #     "logits": torch.cat(best_logits),
    #     "labels": torch.cat(best_labels)
    # }, f"outputs_noniid_{expert_id}.pt")

    wandb.finish()


# ====================================================
# Build and Train 4 Non-IID Experts
# ====================================================
def run_noniid():
    trainset_full = torchvision.datasets.CIFAR100(root='./data', train=True, download=True)
    class_splits = [list(range(i * 25, (i + 1) * 25)) for i in range(4)]

    for i, class_range in enumerate(class_splits):
        class_to_new_label = {cls: new_lbl for new_lbl, cls in enumerate(class_range)}
        trainset = SubsetRemapped(trainset_full, class_range, class_to_new_label, transform=transform_train)
        testset = SubsetRemapped(testset_full, class_range, class_to_new_label, transform=transform_test)
        train_noniid_expert(trainset, testset, expert_id=i, class_range=class_range)


if __name__ == "__main__":
    run_noniid()
