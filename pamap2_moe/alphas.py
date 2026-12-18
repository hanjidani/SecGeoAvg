import torch
import torch.nn as nn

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
        fused = gated_logits_list[0]
        for z in gated_logits_list[1:]:
            fused = fused * z
        return fused

    def forward(self, expert_logits):
        gated = []
        for i, logit in enumerate(expert_logits):
            normed = self.norms[i](logit)
            gate = torch.sigmoid(self.alphas[i])
            gated.append(normed * gate)

        fused = self.fuse(gated)
        return self.mlp(fused)

# ---- Config ----
model_path = "models/moe_adaptor.pt"
input_dim = 32       # adjust based on your logit vector size
num_experts = 4
hidden_dim = 64
num_classes = 12
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Load model ----
model = MoEAdaptor(
    input_dim=input_dim,
    num_experts=num_experts,
    hidden_dim=hidden_dim,
    num_classes=num_classes,
    dropout_p=0.3
).to(device)

checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint)
model.eval()

# ---- Print alphas and sigmoid(alphas) ----
print("🔍 Expert Alpha Vectors:")
for i, alpha in enumerate(model.alphas):
    alpha_vector = alpha.data.cpu().numpy()
    sigmoid_alpha = torch.sigmoid(alpha).data.cpu().numpy()

    print(f"\nExpert {i}")
    print(f"α_{i}.shape = {alpha_vector.shape}")
    print(f"α_{i} =\n{alpha_vector}")
    print(f"σ(α_{i}) =\n{sigmoid_alpha}")
