import os
import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import OneHotEncoder
from tqdm import tqdm
import pandas as pd
import functions as fn
from torch.utils.data import DataLoader
# Secure server simulation


if not ("test_logits.pt" in os.listdir() and "test_logits.pt" in os.listdir()):
    print("📂 Loading data...")
    data = fn.load_subjects(root="PAMAP2_Dataset_Final/PAMAP2_Dataset/Protocol/subject")

    data = fn.fix_data(data)

    # Show dataset describtion
    print('Size of the data: ', data.size)
    print('Shape of the data: ', data.shape)
    print('Number of columns in the data: ', len(data.columns))
    result_id = data.groupby(['id']).mean().reset_index()
    print('Number of uniqe ids in the data: ', len(result_id))
    result_act = data.groupby(['activity_id']).mean().reset_index()
    print('Numbe of uniqe activitys in the data: ',len(result_act))

    X_train, X_test, y_train, y_test = fn.split_train_test(data)
    print('Train shape X :',X_train.shape,' y ', y_train.shape)
    print('Test shape X :',X_test.shape,' y ', y_test.shape)

    new_data = data.copy().reset_index()
    # new_data = new_data.drop('index',axis=1)
    # new_data = new_data.reset_index()
    new_cols = None 
    for subject in range(101,110):
        prev_act_1 = new_data[new_data['id'] == subject]
        start = prev_act_1.head(2).index[1]
        end = prev_act_1.tail(1).index[0]
        prev_act_1 = prev_act_1.loc[start:end+1]
        new_cols_1 = pd.DataFrame()
        new_cols_1['prev_aid'] = prev_act_1['activity_id']
        new_cols_1['prev_hr'] = prev_act_1['heart_rate']
        new_cols_1['index'] = prev_act_1['index'] + 1
        if new_cols is None:
            new_cols = new_cols_1
        else:
            # new_cols = new_cols.append(new_cols_1)
            new_cols = pd.concat([new_cols, new_cols_1], ignore_index=True)
    new_cols = new_data.merge(new_cols, on='index', how='left')
    new_cols = new_cols.dropna()

    X_train, X_test, y_train, y_test = fn.split_train_test(new_cols)
    print('Train shape X :',X_train.shape,' y ', y_train.shape)
    print('Test shape X :',X_test.shape,' y ', y_test.shape)

    X_lstm_train, y_lstm_train = fn.create_lstm_data(X_train, y_train)
    X_lstm_test, y_lstm_test = fn.create_lstm_data(X_test, y_test)
    hot = OneHotEncoder(handle_unknown='ignore', sparse=False)
    hot.fit(y_lstm_train)
    hot.fit(y_lstm_test)

    y_lstm_train = hot.transform(y_lstm_train)
    y_lstm_test = hot.transform(y_lstm_test)
    print('Train shape X lstm :',X_lstm_train.shape,' y ', y_lstm_train.shape)
    print('Test shape X lstm :',X_lstm_test.shape,' y ', y_lstm_test.shape)

    # Corrected One-hot Encoding for labels
    hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
    y_train_encoded = hot_encoder.fit_transform(y_train.reshape(-1, 1))
    y_test_encoded = hot_encoder.transform(y_test.reshape(-1, 1))

    hand_indices = [new_cols.columns.get_loc(col) for col in new_cols.columns if 'hand' in col]
    chest_indices = [new_cols.columns.get_loc(col) for col in new_cols.columns if 'chest' in col]
    ankle_indices = [new_cols.columns.get_loc(col) for col in new_cols.columns if 'ankle' in col]
    heart_rate_index = [new_cols.columns.get_loc('heart_rate')]

    nodes_indices = {
        "Hand": hand_indices,
        "Chest": chest_indices,
        "Ankle": ankle_indices,
        "Heart_Rate": heart_rate_index
    }

    results = {}
    step_back = 50
    # for node_name, indices in nodes_indices.items():
    node_name, indices = list(nodes_indices.items())[3]

    # print(f"\n🚩 Training Node: {node_name}")

    X_train_node = X_train[:, indices]
    X_test_node = X_test[:, indices]

    # ✅ Align y properly: make sure it's LONGER than X
    y_train_node = y_train[:X_train_node.shape[0] + step_back]
    y_test_node = y_test[:X_test_node.shape[0] + step_back]

    print(f"🧪 X: {X_train_node.shape}, y: {y_train_node.shape}")

    # Create sequences
    X_lstm_train, y_lstm_train_ids = fn.create_lstm_data(X_train_node, y_train_node, step_back=step_back)
    X_lstm_test, y_lstm_test_ids = fn.create_lstm_data(X_test_node, y_test_node, step_back=step_back)

    # One-hot encode labels
    y_lstm_train = hot_encoder.transform(y_lstm_train_ids.reshape(-1, 1))
    y_lstm_test = hot_encoder.transform(y_lstm_test_ids.reshape(-1, 1))

    # -------------------------------
    # 3️⃣ Load frozen Keras experts
    # -------------------------------
    print("🔗 Loading frozen Keras models...")

    # -------------------------------
    # 4️⃣ Prepare per-node data slices + dummy calls
    # -------------------------------
    # hand_logits_model = tf.keras.Model(inputs=inputs_hand, outputs=hand_model.layers[-2].output)

    # --- HAND ---
    X_train_hand = X_train[:, hand_indices]
    X_test_hand = X_test[:, hand_indices]
    X_lstm_train_hand, _ = fn.create_lstm_data(X_train_hand, y_train[:X_train_hand.shape[0]+step_back], step_back=step_back)
    X_lstm_test_hand, _ = fn.create_lstm_data(X_test_hand, y_test[:X_test_hand.shape[0]+step_back], step_back=step_back)
    hand_model = tf.keras.models.load_model("models/Hand_lstm_model.h5")
    inputs_hand = tf.keras.Input(shape=(X_lstm_train_hand.shape[1], X_lstm_train_hand.shape[2]), name="hand_input_override")
    x_hand = inputs_hand
    for layer in hand_model.layers[:-1]:  # up to last Dense
        x_hand = layer(x_hand)
    hand_logits_model = tf.keras.Model(inputs=inputs_hand, outputs=x_hand)

    # --- CHEST ---
    X_train_chest = X_train[:, chest_indices]
    X_test_chest = X_test[:, chest_indices]
    X_lstm_train_chest, _ = fn.create_lstm_data(X_train_chest, y_train[:X_train_chest.shape[0]+step_back], step_back=step_back)
    X_lstm_test_chest, _ = fn.create_lstm_data(X_test_chest, y_test[:X_test_chest.shape[0]+step_back], step_back=step_back)
    chest_model = tf.keras.models.load_model("models/Chest_lstm_model.h5")
    inputs_chest = tf.keras.Input(
        shape=(X_lstm_train_chest.shape[1], X_lstm_train_chest.shape[2]),
        name="chest_input_override"
    )
    x_chest = inputs_chest
    for layer in chest_model.layers[:-1]:
        x_chest = layer(x_chest)
    chest_logits_model = tf.keras.Model(inputs=inputs_chest, outputs=x_chest)

    # --- ANKLE ---
    X_train_ankle = X_train[:, ankle_indices]
    X_test_ankle = X_test[:, ankle_indices]
    X_lstm_train_ankle, _ = fn.create_lstm_data(X_train_ankle, y_train[:X_train_ankle.shape[0]+step_back], step_back=step_back)
    X_lstm_test_ankle, _ = fn.create_lstm_data(X_test_ankle, y_test[:X_test_ankle.shape[0]+step_back], step_back=step_back)
    ankle_model = tf.keras.models.load_model("models/Ankle_lstm_model.h5")
    inputs_ankle = tf.keras.Input(
        shape=(X_lstm_train_ankle.shape[1], X_lstm_train_ankle.shape[2]),
        name="ankle_input_override"
    )
    x_ankle = inputs_ankle
    for layer in ankle_model.layers[:-1]:
        x_ankle = layer(x_ankle)
    ankle_logits_model = tf.keras.Model(inputs=inputs_ankle, outputs=x_ankle)


    # --- HR ---
    X_train_hr = X_train[:, heart_rate_index]
    X_test_hr = X_test[:, heart_rate_index]
    X_lstm_train_hr, _ = fn.create_lstm_data(X_train_hr, y_train[:X_train_hr.shape[0]+step_back], step_back=step_back)
    X_lstm_test_hr, _ = fn.create_lstm_data(X_test_hr, y_test[:X_test_hr.shape[0]+step_back], step_back=step_back)
    hr_model = tf.keras.models.load_model("models/Heart_Rate_lstm_model.h5")
    inputs_hr = tf.keras.Input(
        shape=(X_lstm_train_hr.shape[1], X_lstm_train_hr.shape[2]),
        name="hr_input_override"
    )
    x_hr = inputs_hr
    for layer in hr_model.layers[:-1]:
        x_hr = layer(x_hr)
    hr_logits_model = tf.keras.Model(inputs=inputs_hr, outputs=x_hr)
    # -------------------------------
    # 5️⃣ Run frozen logits
    # -------------------------------
    print("⚙️ Generating expert logits for TRAIN...")
    hand_logits_train = hand_logits_model.predict(X_lstm_train_hand, batch_size=128)
    chest_logits_train = chest_logits_model.predict(X_lstm_train_chest, batch_size=128)
    ankle_logits_train = ankle_logits_model.predict(X_lstm_train_ankle, batch_size=128)
    hr_logits_train = hr_logits_model.predict(X_lstm_train_hr, batch_size=128)

    print("⚙️ Generating expert logits for TEST...")
    hand_logits_test = hand_logits_model.predict(X_lstm_test_hand, batch_size=128)
    chest_logits_test = chest_logits_model.predict(X_lstm_test_chest, batch_size=128)
    ankle_logits_test = ankle_logits_model.predict(X_lstm_test_ankle, batch_size=128)
    hr_logits_test = hr_logits_model.predict(X_lstm_test_hr, batch_size=128)

    # -------------------------------
    # 6️⃣ Align labels safely
    # -------------------------------
    N_train = min(len(hand_logits_train), len(chest_logits_train), len(ankle_logits_train), len(hr_logits_train))
    N_test = min(len(hand_logits_test), len(chest_logits_test), len(ankle_logits_test), len(hr_logits_test))

    y_train_idx = np.argmax(y_lstm_train, axis=1)[:N_train]
    y_test_idx = np.argmax(y_lstm_test, axis=1)[:N_test]

    # -------------------------------
    # 7️⃣ PyTorch Dataset
    # -------------------------------
    torch.save({
        'logits_hand': hand_logits_train,
        'logits_chest': chest_logits_train,
        'logits_ankle': ankle_logits_train,
        'logits_hr': hr_logits_train,
        'labels': y_train_idx
    }, 'train_logits.pt')
    torch.save({
    'logits_hand': hand_logits_test,
    'logits_chest': chest_logits_test,
    'logits_ankle': ankle_logits_test,
    'logits_hr': hr_logits_test,
    'labels': y_test_idx
    }, 'test_logits.pt')

    # train_ds = LogitsDataset(
    #     [hand_logits_train, chest_logits_train, ankle_logits_train, hr_logits_train],
    #     y_train_idx
    # )
    # test_ds = LogitsDataset(
    #     [hand_logits_test, chest_logits_test, ankle_logits_test, hr_logits_test],
    #     y_test_idx
    # )
    # train_ds = LogitsDataset(
    #     [hand_logits_train],
    #     y_train_idx
    # )
    # test_ds = LogitsDataset(
    #     [hand_logits_test],
    #     y_test_idx
    # )
class LogitsDataset(Dataset):
    def __init__(self, logits_list, labels):
        self.logits_list = [torch.tensor(x, dtype=torch.float32) for x in logits_list]
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return [logit[idx] for logit in self.logits_list], self.labels[idx]

blob = torch.load('train_logits.pt')

train_ds = LogitsDataset(
    [blob['logits_hand'],
     blob['logits_chest'],
     blob['logits_ankle'],
     blob['logits_hr']],
    blob['labels']
)
hand_logits_train = blob['logits_hand']
mean_hand = torch.tensor(blob['logits_hand']).mean(dim=0)  # shape: [D]
mean_chest = torch.tensor(blob['logits_chest']).mean(dim=0)
mean_ankle = torch.tensor(blob['logits_ankle']).mean(dim=0)
mean_hr = torch.tensor(blob['logits_hr']).mean(dim=0)
# Stack into a list
mean_logits_list = [mean_hand, mean_chest, mean_ankle, mean_hr]

blob = torch.load('test_logits.pt')

test_ds = LogitsDataset(
    [blob['logits_hand'],
     blob['logits_chest'],
     blob['logits_ankle'],
     blob['logits_hr']],
    blob['labels']
)
batch_size = 256
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

class SecureFusionServer(nn.Module):
    def __init__(self, alpha_path, input_dim, num_experts):
        super().__init__()
        checkpoint = torch.load(alpha_path, map_location=device)
        self.input_dim = input_dim
        self.num_experts = num_experts

        self.alphas = [
            torch.sigmoid(checkpoint[f'alphas.{i}']).detach()
            for i in range(num_experts)
        ]
        self.norms = nn.ModuleList([
            nn.LayerNorm(input_dim) for _ in range(num_experts)
        ])

    def forward(self, expert_logits):
        weighted = []
        for i, logit in enumerate(expert_logits):
            normed = self.norms[i](logit)
            weighted.append(normed * self.alphas[i])

        fused = weighted[0]
        for z in weighted[1:]:
            fused = fused * z
        return fused

# Load saved logits
blob = torch.load("test_logits.pt")

# Prepare dataset
test_ds = LogitsDataset(
    [blob['logits_hand'],
     blob['logits_chest'],
     blob['logits_ankle'],
     blob['logits_hr']],
    blob['labels']
)

import torch
import torch.nn as nn

class ExpertServer:
    def __init__(self, expert_idx: int, alpha: torch.nn.Parameter, norm_layer: nn.LayerNorm, device='cpu'):
        self.alpha = alpha.to(device)
        self.norm = norm_layer.to(device)
        self.device = device

    def process(self, logits):
        """
        logits: torch.Tensor of shape [B, D] (from local expert)
        returns: gated and normalized logits
        """
        logits = logits.to(self.device)
        normed = self.norm(logits)
        gate = torch.sigmoid(self.alpha)  # shape [D]
        gated = normed * gate
        return gated

class MoEAdaptor(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim, num_classes, dropout_p=0.3):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim

        self.alphas = nn.ParameterList([
            nn.Parameter(torch.ones(input_dim)) for _ in range(num_experts)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(input_dim) for _ in range(num_experts)
        ])

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_classes)
        )

    def fuse(self, gated_logits_list):
        # You can switch between * or + fusion here
        fused = gated_logits_list[0]
        for z in gated_logits_list[1:]:
            fused = fused * z  # or fused += z
        return fused

    def forward(self, expert_logits):
        gated = []
        for i, logit in enumerate(expert_logits):
            normed = self.norms[i](logit)
            gate = torch.sigmoid(self.alphas[i])
            gated.append(normed * gate)

        fused = self.fuse(gated)
        return self.mlp(fused)

from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load saved model
model = MoEAdaptor(
    input_dim=blob['logits_hand'].shape[1],
    num_experts=4,
    hidden_dim=64,
    num_classes=12,
    dropout_p=0.3
).to(device)
model.load_state_dict(torch.load("models/moe_adaptor.pt", map_location=device))
model.eval()

# Create ExpertServer instances for each expert
expert_servers = [
    ExpertServer(i, model.alphas[i], model.norms[i], device=device)
    for i in range(model.num_experts)
]

test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

correct = 0
total = 0

def test_with_missing_expert_mean_fallback(expert_servers, model, test_loader, missing_idx, mean_logits_list):
    correct, total = 0, 0
    with torch.no_grad():
        for expert_logits_batch, labels in test_loader:
            gated_batch = []
            for i, expert in enumerate(expert_servers):
                if i == missing_idx:
                    # Expand mean vector to batch size
                    B = expert_logits_batch[0].shape[0]
                    mean_vec = mean_logits_list[i].unsqueeze(0).expand(B, -1).to(device)
                    gated = expert.process(mean_vec)
                else:
                    gated = expert.process(expert_logits_batch[i])
                gated_batch.append(gated)

            fused = model.fuse(gated_batch)
            outputs = model.mlp(fused)
            preds = outputs.argmax(dim=1)

            correct += (preds.cpu() == labels).sum().item()
            total += labels.size(0)

    return correct / total

def test_with_missing_expert(expert_servers, model, test_loader, missing_idx):
    correct, total = 0, 0
    with torch.no_grad():
        for expert_logits_batch, labels in test_loader:
            gated_batch = []
            for i, expert in enumerate(expert_servers):
                if i == missing_idx:
                    # Inject dummy vector
                    dummy = torch.ones_like(expert_logits_batch[i])
                    gated_batch.append(dummy.to(device))
                else:
                    gated = expert.process(expert_logits_batch[i])
                    gated_batch.append(gated)

            fused = model.fuse(gated_batch)
            outputs = model.mlp(fused)
            preds = outputs.argmax(dim=1)

            correct += (preds.cpu() == labels).sum().item()
            total += labels.size(0)

    return correct / total

def test_with_missing_expert_alpha_t(expert_servers, model, test_loader, missing_idx):
    correct, total = 0, 0
    with torch.no_grad():
        for expert_logits_batch, labels in test_loader:
            gated_batch = []
            for i, expert in enumerate(expert_servers):
                if i == missing_idx:
                    # Expand mean vector to batch size
                    gated = expert.process(torch.ones_like(expert_logits_batch[i]))
                    gated_batch.append(gated)
                else:
                    gated = expert.process(expert_logits_batch[i])
                gated_batch.append(gated)

            fused = model.fuse(gated_batch)
            outputs = model.mlp(fused)
            preds = outputs.argmax(dim=1)

            correct += (preds.cpu() == labels).sum().item()
            total += labels.size(0)

    return correct / total

full_acc = test_with_missing_expert(expert_servers, model, test_loader, missing_idx=None)

full_acc = test_with_missing_expert_mean_fallback(expert_servers, model, test_loader, missing_idx=None, mean_logits_list=mean_logits_list)

for i, name in enumerate(["Hand", "Chest", "Ankle", "HeartRate"]):
    acc = test_with_missing_expert_alpha_t(expert_servers, model, test_loader, missing_idx=i)
    drop = full_acc - acc
    print(f"🧪 Missing {name}: Acc={acc:.4f}, Drop={drop:.4f}")
