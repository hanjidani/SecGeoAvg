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

import functions as fn  # your data helpers

# -------------------------------
# CONFIG
# -------------------------------
step_back = 50
batch_size = 256
hidden_dim = 64
dropout_p = 0.3
epochs = 20

root = "PAMAP2_Dataset_Final/PAMAP2_Dataset/Protocol/subject"
class LogitsDataset(Dataset):
    def __init__(self, logits_list, labels):
        self.logits_list = [torch.tensor(x, dtype=torch.float32) for x in logits_list]
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return [logit[idx] for logit in self.logits_list], self.labels[idx]
# -------------------------------
# 1️⃣ Load raw dataset
# -------------------------------
def load_data(var):
    print("📂 Loading data with noise: ", str(noise_std))
    data = fn.load_subjects(root="PAMAP2_Dataset_Final/PAMAP2_Dataset/Protocol/subject")

    data = fn.fix_data(data)
    # data = fn.add_noise_to_data(data, noise_std=noise_std)
    # data = fn.add_variance_scaled_noise(data, noise_std)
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

    # X_train, X_test, y_train, y_test = fn.split_train_test(new_cols)
    X_train, X_test, y_train, y_test = fn.split_train_test_with_noise(new_cols, var)
    print('Train shape X :',X_train.shape,' y ', y_train.shape)
    print('Test shape X :',X_test.shape,' y ', y_test.shape)

    X_lstm_train, y_lstm_train = fn.create_lstm_data(X_train, y_train, step_back=50)
    X_lstm_test, y_lstm_test = fn.create_lstm_data(X_test, y_test, step_back=50)
    hot = OneHotEncoder(handle_unknown='ignore', sparse=False)
    hot.fit(y_lstm_train)
    hot.fit(y_lstm_test)

    y_lstm_train = hot.transform(y_lstm_train)
    y_lstm_test = hot.transform(y_lstm_test)
    print('Train shape X lstm :',X_lstm_train.shape,' y ', y_lstm_train.shape)
    print('Test shape X lstm :',X_lstm_test.shape,' y ', y_lstm_test.shape)
    # Evaluate the main model
    model = tf.keras.models.load_model("models/Baseline.h5")
    loss, accuracy = model.evaluate(X_lstm_test, y_lstm_test)

    print(f"✅ Evaluation Results — Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")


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
    # print("⚙️ Generating expert logits for TRAIN...")
    # hand_logits_train = hand_logits_model.predict(X_lstm_train_hand, batch_size=128)
    # chest_logits_train = chest_logits_model.predict(X_lstm_train_chest, batch_size=128)
    # ankle_logits_train = ankle_logits_model.predict(X_lstm_train_ankle, batch_size=128)
    # hr_logits_train = hr_logits_model.predict(X_lstm_train_hr, batch_size=128)

    print("⚙️ Generating expert logits for TEST...")
    hand_logits_test = hand_logits_model.predict(X_lstm_test_hand, batch_size=128)
    chest_logits_test = chest_logits_model.predict(X_lstm_test_chest, batch_size=128)
    ankle_logits_test = ankle_logits_model.predict(X_lstm_test_ankle, batch_size=128)
    hr_logits_test = hr_logits_model.predict(X_lstm_test_hr, batch_size=128)

    # -------------------------------
    # 6️⃣ Align labels safely
    # -------------------------------
    # N_train = min(len(hand_logits_train), len(chest_logits_train), len(ankle_logits_train), len(hr_logits_train))
    N_test = min(len(hand_logits_test), len(chest_logits_test), len(ankle_logits_test), len(hr_logits_test))

    # y_train_idx = np.argmax(y_lstm_train, axis=1)[:N_train]
    y_test_idx = np.argmax(y_lstm_test, axis=1)[:N_test]

    # -------------------------------
    # 7️⃣ PyTorch Dataset
    # -------------------------------
    # torch.save({
    #     'logits_hand': hand_logits_train,
    #     'logits_chest': chest_logits_train,
    #     'logits_ankle': ankle_logits_train,
    #     'logits_hr': hr_logits_train,
    #     'labels': y_train_idx
    # }, 'train_logits.pt')
    torch.save({
    'logits_hand': hand_logits_test,
    'logits_chest': chest_logits_test,
    'logits_ankle': ankle_logits_test,
    'logits_hr': hr_logits_test,
    'labels': y_test_idx
    }, 'temp.pt')


    blob = torch.load('temp.pt')

    test_ds = LogitsDataset(
        [blob['logits_hand'],
        blob['logits_chest'],
        blob['logits_ankle'],
        blob['logits_hr']],
        blob['labels']
    )
    return test_ds, blob['logits_hand'].shape[1], accuracy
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


# blob = torch.load('train_logits.pt')

# train_ds = LogitsDataset(
#     [blob['logits_hand'],
#      blob['logits_chest'],
#      blob['logits_ankle'],
#      blob['logits_hr']],
#     blob['labels']
# )
# hand_logits_train = blob['logits_hand']
# blob = torch.load('test_logits.pt')

# test_ds = LogitsDataset(
#     [blob['logits_hand'],
#      blob['logits_chest'],
#      blob['logits_ankle'],
#      blob['logits_hr']],
#     blob['labels']
# )
# train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)


# -------------------------------
# 8️⃣ MoE Adaptor
# -------------------------------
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

    def forward(self, expert_logits):
        weighted = []
        for i, logit in enumerate(expert_logits):
            normed = self.norms[i](logit)
            gate = torch.sigmoid(self.alphas[i])
            weighted.append(normed * gate)

        fused = weighted[0]
        for z in weighted[1:]:
            fused = fused * z

        return self.mlp(fused)


class MoEAdaptorWeightedAverage(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim, num_classes, dropout_p=0.3):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim

        self.norms = nn.ModuleList([
            nn.LayerNorm(input_dim) for _ in range(num_experts)
        ])

        # One scalar logit per expert → softmax gives weights
        self.gate_logits = nn.Parameter(torch.zeros(num_experts))

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, expert_logits):
        # Normalize each expert's logits
        normed_experts = [
            self.norms[i](expert_logits[i]) for i in range(self.num_experts)
        ]  # each is [B, D]

        # Compute softmax weights: shape [num_experts]
        weights = torch.softmax(self.gate_logits, dim=0)

        # Weighted sum of experts: fused = sum(w_i * expert_i)
        fused = sum(w * e for w, e in zip(weights, normed_experts))  # shape [B, D]

        return self.mlp(fused)

# -------------------------------
# 🔟 Final Evaluation
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_experts = 4
num_classes = 12
results = []
# noise_levels = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9, 1, 1.5, 2, 2.5, 5, 10, 15, 20, 25, 50, 100, 500, 1000, 5000, 10000]
noise_levels = np.geomspace(0.000001, 1)
for noise_std in noise_levels:
    print(f"\n🔁 Evaluating Noise STD = {noise_std:.2f}")

    # Load noisy dataset ONCE
    test_dataset, input_dim, acc = load_data(noise_std)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ----- Geometric Mean Model -----
    model_geom = MoEAdaptor(input_dim, num_experts, hidden_dim, num_classes).to(device)
    model_geom.load_state_dict(torch.load("models/moe_adaptor.pt"))
    model_geom.eval()

    correct_geom = 0
    with torch.no_grad():
        for expert_logits, labels in test_loader:
            expert_logits = [x.to(device) for x in expert_logits]
            labels = labels.to(device)
            outputs = model_geom(expert_logits)
            preds = outputs.argmax(dim=1)
            correct_geom += (preds == labels).sum().item()
    acc_geom = correct_geom / len(test_loader.dataset)

    # ----- Arithmetic Mean Model -----
    model_arith = MoEAdaptorWeightedAverage(input_dim, num_experts, hidden_dim, num_classes).to(device)
    model_arith.load_state_dict(torch.load("models/moe_adaptor_mean.pt"))
    model_arith.eval()

    correct_arith = 0
    with torch.no_grad():
        for expert_logits, labels in test_loader:
            expert_logits = [x.to(device) for x in expert_logits]
            labels = labels.to(device)
            outputs = model_arith(expert_logits)
            preds = outputs.argmax(dim=1)
            correct_arith += (preds == labels).sum().item()
    acc_arith = correct_arith / len(test_loader.dataset)

    print(f"🎯 Geometric Acc = {acc_geom:.4f} | Arithmetic Acc = {acc_arith:.4f} | Baseline Acc = {acc:.4f}")
    results.append((noise_std, acc_geom, acc_arith, acc))

# Save Results
df = pd.DataFrame(results, columns=["noise_std", "acc_geom", "acc_arith", "acc_baseline"])
df.to_csv("moe_noise_robustness_var_norm.csv", index=False)
import matplotlib.pyplot as plt
# Plot Results
plt.figure()
plt.plot(df["noise_std"], df["acc_geom"], label="Geometric")
plt.plot(df["noise_std"], df["acc_arith"], label="Arithmetic")
plt.plot(df["noise_std"], df["acc_baseline"], label="Baseline")
plt.xlabel("Noise Std Dev")
plt.ylabel("Test Accuracy")
plt.title("MoE Fusion Robustness to Sensor Noise")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("moe_robustness_plot_scaled.png")
print("✅ Saved CSV and plot to `output/` folder.")