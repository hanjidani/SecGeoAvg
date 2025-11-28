import functions as fn
from sklearn.preprocessing import OneHotEncoder
import models
import pandas as pd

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
node_name, indices = list(nodes_indices.items())[2]

print(f"\n🚩 Training Node: {node_name}")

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

# # Train the node model
# model, acc = models.train_ankle_lstm(
#     X_lstm_train,
#     y_lstm_train,
#     X_lstm_test,
#     y_lstm_test,
#     epochs=20,
#     batch_size=128,
#     # node_name=node_name
# )

# results[node_name] = acc

# # ✅ Save the trained model
# model.save(f"models/{node_name}_lstm_model.h5")

# print(node_name, acc)

# print(node_name, "End")

train = "torch"
train = "keras"
if train == "torch":
    model, acc = models.train_ankle_lstm_pytorch(
        X_lstm_train,
        y_lstm_train,
        X_lstm_test,
        y_lstm_test,
        epochs=20,
        batch_size=128,
        node_name=node_name  # e.g. "Hand"
    )
    results[node_name] = acc
elif train == "keras":
    # Train the node model
    model, acc = models.train_ankle_lstm(
        X_lstm_train,
        y_lstm_train,
        X_lstm_test,
        y_lstm_test,
        epochs=20,
        batch_size=128,
        # node_name=node_name
    )
    # ✅ Save the trained model
    model.save(f"models/{node_name}_lstm_model.h5")

print(node_name, acc)