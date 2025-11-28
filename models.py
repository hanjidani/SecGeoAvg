from keras.models import Sequential
from keras.models import Model
from keras.layers import Dense, Input, LSTM, Dropout
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau


def train_hand_lstm(X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    model = Sequential()

    model.add(Bidirectional(LSTM(16, return_sequences=True,
                                 kernel_regularizer=l2(0.005),
                                 recurrent_dropout=0.5),
                            input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dropout(0.5))

    model.add(LSTM(8,
                   kernel_regularizer=l2(0.005),
                   recurrent_dropout=0.5))
    model.add(Dropout(0.5))

    # model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.01)))
    # model.add(Dropout(0.5))

    # Removed the second Dense(64)
    model.add(Dense(32, activation='relu', kernel_regularizer=l2(0.005)))
    model.add(Dropout(0.5))

    model.add(Dense(y_train.shape[1], activation='softmax'))

    optimizer = Adam(learning_rate=0.001)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=epochs,
                        batch_size=batch_size,
                        verbose=1,
                        callbacks=[early_stop, reduce_lr])


    return model, history
def train_chest_lstm(X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    model = Sequential()
    model.add(Bidirectional(
        LSTM(16, kernel_regularizer=l2(0.01), recurrent_dropout=0.3),
        input_shape=(X_train.shape[1], X_train.shape[2])
    ))
    model.add(Dense(32, activation='relu', kernel_regularizer=l2(0.01)))
    model.add(Dropout(0.3))
    model.add(Dense(y_train.shape[1], activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stop]
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=1)
    print(f"✅ Chest Val Accuracy: {val_acc:.4f}")

    return model, history

def train_ankle_lstm(X_train, y_train, X_test, y_test, epochs=10, batch_size=128):
    model = Sequential()
    model.add(LSTM(16, input_shape=(X_train.shape[1], X_train.shape[2])))
    # model.add(Dense(64, activation='relu'))
    # model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.1))
    # model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(y_train.shape[1], activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.2)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Node Test Accuracy: {accuracy:.4f}")

    return model, accuracy

def train_hr_lstm(X_train, y_train, X_test, y_test, epochs=100, batch_size=64):
    model = Sequential()
    model.add(Bidirectional(LSTM(
        64,
        return_sequences=True,
        recurrent_dropout=0.2,
        kernel_regularizer=l2(0.001),
        input_shape=(X_train.shape[1], X_train.shape[2])
    )))
    model.add(Bidirectional(LSTM(32, recurrent_dropout=0.2, kernel_regularizer=l2(0.001))))
    model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu', kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.3))
    model.add(Dense(y_train.shape[1], activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    lr_reduce = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-5)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=[early_stop, lr_reduce],
        verbose=1
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Improved Test Accuracy: {accuracy:.4f}")

    return model, accuracy







import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# from models import HandLSTM  # <- Your PyTorch class
import torch
import torch.nn as nn
import torch.nn.functional as F

# Utility for L2 weight decay: this will be handled by the optimizer weight_decay param in PyTorch.

# -----------------------------
# Hand LSTM Node
# -----------------------------

class HandLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super(HandLSTM, self).__init__()
        self.bi_lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=16,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.lstm2 = nn.LSTM(
            input_size=32,  # bidirectional doubles hidden size
            hidden_size=8,
            num_layers=1,
            batch_first=True
        )
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(8, 32)
        self.fc_out = nn.Linear(32, num_classes)

    def forward(self, x):
        out, _ = self.bi_lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)
        out = self.dropout(out)
        out = out[:, -1, :]  # take last timestep
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc_out(out)
        return F.log_softmax(out, dim=1)


# -----------------------------
# Chest LSTM Node
# -----------------------------
class ChestLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ChestLSTM, self).__init__()
        self.bi_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=16,
            num_layers=2,       # stacked LSTM layers
            batch_first=True,
            bidirectional=True,
            dropout=0.3         # dropout between stacked layers
        )
        self.fc1 = nn.Linear(32, 32)  # 16 * 2 (bi-directional)
        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(32, num_classes)

    def forward(self, x):
        out, _ = self.bi_lstm(x)
        out = out[:, -1, :]            # take last time step
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc_out(out)
        return F.log_softmax(out, dim=1)

# -----------------------------
# Ankle LSTM Node
# -----------------------------

class AnkleLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ChestLSTM, self).__init__()
        self.bi_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=16,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        self.fc1 = nn.Linear(32, 32)
        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(32, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = self.dropout(out)
        out = F.relu(self.fc3(out))
        out = F.relu(self.fc4(out))
        out = self.fc_out(out)
        return F.log_softmax(out, dim=1)


# -----------------------------
# Heart Rate LSTM Node
# -----------------------------

class HRLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super(HRLSTM, self).__init__()
        self.bi_lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.bi_lstm2 = nn.LSTM(
            input_size=128,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.fc1 = nn.Linear(64, 64)  # bi_lstm2 is bidirectional, so 32*2
        self.fc2 = nn.Linear(64, 32)
        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(32, num_classes)

    def forward(self, x):
        out, _ = self.bi_lstm1(x)
        out, _ = self.bi_lstm2(out)
        out = out[:, -1, :]
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = F.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc_out(out)
        return F.log_softmax(out, dim=1)

def train_hand_lstm_pytorch(
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=20,
    batch_size=128,
    weight_decay=0.005,
    learning_rate=0.001,
    patience=5,
    node_name="Hand"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Make tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(np.argmax(y_train, axis=1), dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(np.argmax(y_val, axis=1), dtype=torch.long)

    train_ds = TensorDataset(X_train_tensor, y_train_tensor)
    val_ds = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    input_size = X_train.shape[2]
    num_classes = y_train.shape[1]

    model = HandLSTM(input_size=input_size, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    criterion = nn.NLLLoss()

    best_val_loss = float('inf')
    counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                output = model(xb)
                loss = criterion(output, yb)
                val_loss += loss.item() * xb.size(0)
                preds = output.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"models/{node_name}_lstm_model.pt")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("⏹️ Early stopping triggered.")
                break

    print(f"✅ Final Val Accuracy ({node_name} Node): {val_acc:.4f}")

    return model, val_acc

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from models import ChestLSTM  # make sure your file has this class

def train_chest_lstm_pytorch(
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=20,
    batch_size=128,
    weight_decay=0.01,
    learning_rate=0.001,
    patience=5,
    node_name="Chest"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(np.argmax(y_train, axis=1), dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(np.argmax(y_val, axis=1), dtype=torch.long)

    train_ds = TensorDataset(X_train_tensor, y_train_tensor)
    val_ds = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    input_size = X_train.shape[2]
    num_classes = y_train.shape[1]

    model = ChestLSTM(input_size=input_size, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.NLLLoss()

    best_val_loss = float('inf')
    counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                output = model(xb)
                loss = criterion(output, yb)
                val_loss += loss.item() * xb.size(0)
                preds = output.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"models/{node_name}_lstm_model.pt")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("⏹️ Early stopping triggered.")
                break

    print(f"✅ Final Val Accuracy ({node_name} Node): {val_acc:.4f}")

    return model, val_acc

def train_ankle_lstm_pytorch(
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=10,
    batch_size=128,
    learning_rate=0.001,
    patience=5,
    node_name="Ankle"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(np.argmax(y_train, axis=1), dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(np.argmax(y_val, axis=1), dtype=torch.long)

    train_ds = TensorDataset(X_train_tensor, y_train_tensor)
    val_ds = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    input_size = X_train.shape[2]
    num_classes = y_train.shape[1]

    model = AnkleLSTM(input_size=input_size, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.NLLLoss()

    best_val_loss = float('inf')
    counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                output = model(xb)
                loss = criterion(output, yb)
                val_loss += loss.item() * xb.size(0)
                preds = output.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"models/{node_name}_lstm_model.pt")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("⏹️ Early stopping triggered.")
                break

    print(f"✅ Final Val Accuracy ({node_name} Node): {val_acc:.4f}")

    return model, val_acc

from models import HRLSTM

def train_hr_lstm_pytorch(
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=100,
    batch_size=64,
    weight_decay=0.001,
    learning_rate=0.001,
    patience=10,
    node_name="Heart_Rate"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(np.argmax(y_train, axis=1), dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(np.argmax(y_val, axis=1), dtype=torch.long)

    train_ds = TensorDataset(X_train_tensor, y_train_tensor)
    val_ds = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    input_size = X_train.shape[2]
    num_classes = y_train.shape[1]

    model = HRLSTM(input_size=input_size, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    criterion = nn.NLLLoss()

    best_val_loss = float('inf')
    counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                output = model(xb)
                loss = criterion(output, yb)
                val_loss += loss.item() * xb.size(0)
                preds = output.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"models/{node_name}_lstm_model.pt")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("⏹️ Early stopping triggered.")
                break

    print(f"✅ Final Val Accuracy ({node_name} Node): {val_acc:.4f}")

    return model, val_acc
