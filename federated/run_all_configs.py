# ═════════════════════════════ 1 · imports ═══════════════════════════════════
import copy, math, random, csv, numpy as np, torch, torch.nn as nn, time
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

# ═════════════════════════════ 2 · GLOBAL CONFIG ════════════════════════════════════
alpha         = 0.5            # Dirichlet α
R             = 1             # communication rounds
C             = 0.1            # client fraction
SEED          = 2025
milestones    = [95.0, 97.0, 98.0]
lr_global     = 0.05           # learning-rate used in the paper
μ_fixed       = 0.1            # FedProx μ0

# —— Secure aggregation parameters (for exact protocol adaptation) ————
p             = 2147483647     # Prime for finite field ℤ_p (2^31 - 1)
T             = 2              # Max semi-honest colluders
D             = 0              # Max dropouts (assuming 0 for simplicity; add handling if needed)
SCALE         = 1e6            # Quantization scale (reduced for better handling of small values; adjust as needed)

CONFIG = [                       # nine (E,B,u) rows of Table-3
    ( 1, math.inf,   1), ( 5, math.inf,   5), ( 1,  50,  12),
    (20, math.inf,  20), ( 1,  10,  60), ( 5,  50,  60),
    (20,  50, 240), ( 5,  10, 300), (20,  10,1200)
]

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load datasets once
tfm = transforms.Compose([transforms.ToTensor()])
train = datasets.MNIST(".", True,  download=True, transform=tfm)
test  = datasets.MNIST(".", False, download=True, transform=tfm)
test_ld = DataLoader(test, batch_size=1024, shuffle=False)

n_clients, per_client = 100, 600

# ═════════════════════════════ 4 · model ═════════════════════════════════════
class TwoNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 200), nn.ReLU(),
            nn.Linear(200, 200), nn.ReLU(),
            nn.Linear(200, 10))
    def forward(s, x): return s.net(x)

# ═════════════════════════════ 5 · aggregation ═══════════════════════════════
def ihs(x): return torch.log(x + torch.sqrt(x.pow(2)+1))
def rea(upd, w):
    out={}
    for k in upd[0]:
        stk=torch.stack([u[k] for u in upd])
        wv = w.view(*([-1]+[1]*(stk.dim()-1))).to(stk.device)
        gm = torch.sinh((ihs(stk)*wv).sum(0))
        am = (stk*wv).sum(0)
        out[k] = torch.sign(am)*torch.abs(gm)
        out[k] = torch.nan_to_num(out[k])
    return out
def fed_avg(upd,w):
    out=copy.deepcopy(upd[0])
    for k in out: out[k].zero_()
    for u,wi in zip(upd,w.to(out[k].device)):
        for k in out: out[k]+=u[k]*wi
    return out

# —— Secure sum adapted from the described protocol (additive version for sums) ——
def mod_inverse(a, p):
    return pow(a, p - 2, p)  # Fermat's little theorem for prime p

def secure_sum(list_of_tensors, w, p, T, SCALE, DEV):
    """
    Securely compute weighted sum of list_of_tensors using adapted Shamir sharing for sums.
    Assumes no dropouts (D=0), all clients survive.
    Returns weighted sum as float tensor.
    """
    M = len(list_of_tensors)
    if M <= T:
        raise ValueError(f"Not enough clients ({M}) for T={T}")

    alpha = list(range(1, M + 1))  # α_j = j

    # Precompute Lagrange basis coefficients for x=0 (scalars)
    l0 = []
    for l in range(M):
        num = 1
        den = 1
        for kk in range(M):
            k = alpha[kk]
            if kk == l:
                continue
            num = (num * (0 - k)) % p
            den = (den * (alpha[l] - k)) % p
        inv_den = mod_inverse(den, p)
        l0.append((num * inv_den) % p)
    l0 = torch.tensor(l0, dtype=torch.long, device=DEV)

    # Quantize tensors with weights (handle negative)
    q = []
    for i in range(M):
        t_scaled = list_of_tensors[i] * w[i] * SCALE
        t_rounded = t_scaled.round().long()
        t_quant = ((t_rounded % p + p) % p).to(DEV)
        q.append(t_quant)

    # Phase 1: Sharing - Each "client" i generates z_i and polynomials per element
    z = [torch.randint(0, p, q[0].shape, dtype=torch.long, device=DEV) for _ in range(M)]

    # Generate shares: shares[i][j] = p_i(alpha[j])
    shares = [[None for _ in range(M)] for _ in range(M)]
    for i in range(M):
        # Generate coefficients r_d for d=1 to T
        r = [torch.randint(0, p, q[0].shape, dtype=torch.long, device=DEV) for _ in range(T)]
        for j in range(M):
            xa = alpha[j]
            pa = z[i].clone()
            x_pow = xa
            for d in range(T):
                pa = (pa + r[d] * (x_pow % p)) % p
                x_pow = (x_pow * xa) % p
            shares[i][j] = pa

    # Phase 2: Masking - m_i = q_i + z_i mod p
    m = [(q[i] + z[i]) % p for i in range(M)]

    # Phase 3: Each "client" i sums over j: sum_j shares[j][i] % p
    y = [torch.zeros_like(q[0], dtype=torch.long, device=DEV) for _ in range(M)]
    for i in range(M):
        for j in range(M):
            y[i] = (y[i] + shares[j][i]) % p

    # Phase 4: Recover p(0) = sum z_i via interpolation at x=0
    p0 = torch.zeros_like(q[0], dtype=torch.long, device=DEV)
    for i in range(M):
        p0 = (p0 + y[i] * l0[i]) % p

    # Compute sum m_i % p
    total_m = torch.zeros_like(q[0], dtype=torch.long, device=DEV)
    for i in range(M):
        total_m = (total_m + m[i]) % p

    # Recovered sum_q = total_m - p0 % p
    recovered_sum = (total_m - p0) % p

    # Handle signed values (map to -p/2 to p/2)
    recovered_sum = torch.where(recovered_sum > (p - 1) // 2, recovered_sum - p, recovered_sum)

    # Dequantize to float
    sum_float = recovered_sum.float() / SCALE
    return sum_float

# Secure REA using secure_sum for am and sum_ihs
def secure_rea(upd, w, p, T, SCALE, DEV):
    out = {}
    for k in upd[0]:
        # Collect list of tensors for this key
        list_u = [u[k] for u in upd]

        # Secure am = weighted sum of u
        am = secure_sum(list_u, w, p, T, SCALE, DEV)

        # Secure sum_ihs = weighted sum of ihs(u)
        list_ihs = [ihs(u[k]) for u in upd]
        sum_ihs = secure_sum(list_ihs, w, p, T, SCALE, DEV)

        # Compute gm = sinh(sum_ihs)
        gm = torch.sinh(sum_ihs)

        out[k] = torch.sign(am) * torch.abs(gm)
        out[k] = torch.nan_to_num(out[k])
    return out

# ═════════════════════════════ 6 · client loaders ════════════════════════════
class SGDClient:
    def __init__(s,ds, B_local): 
        batch_size = 1 if len(ds) == 0 else (len(ds) if math.isinf(B_local) else int(B_local))
        s.ld=DataLoader(ds, batch_size=batch_size, shuffle=True)
    def train(s,m,lr=lr_global, E_local=1, u_local=math.inf):
        m.train(); opt=torch.optim.SGD(m.parameters(),lr)
        seen=0
        for _ in range(E_local):
            for x,y in s.ld:
                if seen>=u_local: break
                x,y=x.to(DEV),y.to(DEV)
                opt.zero_grad(); nn.functional.cross_entropy(m(x),y).backward(); opt.step()
                seen+=1
            if seen>=u_local: break

class ProxClient:
    def __init__(s,ds, B_local, μ): 
        batch_size = 1 if len(ds) == 0 else (len(ds) if math.isinf(B_local) else int(B_local))
        s.ld=DataLoader(ds, batch_size=batch_size, shuffle=True); s.μ=μ
    def train(s,m,w_t,lr=lr_global, E_local=1, u_local=math.inf):
        w0=[p.data.clone() for p in w_t.parameters()]
        opt=torch.optim.SGD(m.parameters(),lr); seen=0
        for _ in range(E_local):
            for x,y in s.ld:
                if seen>=u_local: break
                x,y=x.to(DEV),y.to(DEV)
                opt.zero_grad()
                ce=nn.functional.cross_entropy(m(x),y)
                prox=sum(((p-p0)**2).sum() for p,p0 in zip(m.parameters(),w0))
                (ce+0.5*s.μ*prox).backward(); opt.step(); seen+=1
            if seen>=u_local: break

class ARUClient:
    ωi,ωd,ωa,P,δ=1.5,.7,.5,5,1e-3
    def __init__(s,ds, B_local, μ0=.1,μmin=1e-4,μmax=10.): 
        batch_size = 1 if len(ds) == 0 else (len(ds) if math.isinf(B_local) else int(B_local))
        s.ld=DataLoader(ds, batch_size=batch_size, shuffle=True); s.μ,s.lo,s.hi=μ0,μmin,μmax; s.lh=s.gh=[]
    def train(s,m,w_t,lr=lr_global, E_local=1, u_local=math.inf):
        w0=[p.data.clone() for p in w_t.parameters()]
        opt=torch.optim.SGD(m.parameters(),lr); seen=0
        for _ in range(E_local):
            for x,y in s.ld:
                if seen>=u_local: break
                x,y=x.to(DEV),y.to(DEV)
                opt.zero_grad()
                ce=nn.functional.cross_entropy(m(x),y)
                prox=sum(((p-p0)**2).sum() for p,p0 in zip(m.parameters(),w0))
                (ce+0.5*s.μ*prox).backward(); opt.step(); seen+=1
            if seen>=u_local: break
        # μ update
        if len(s.ld.dataset) == 0:
            return s.μ  # Skip update if no data
        a=next(iter(s.ld)); a=(a[0].to(DEV),a[1].to(DEV))
        ll=nn.functional.cross_entropy(m(a[0]),a[1]).item()
        lg=nn.functional.cross_entropy(w_t(a[0]),a[1]).item()
        s.lh=(s.lh+[ll])[-s.P:]; s.gh=(s.gh+[lg])[-s.P:]
        if ll>(1+s.δ)*lg: s.μ=min(s.μ*s.ωi,s.hi)
        elif ll<(1-s.δ)*lg and np.mean(s.lh)<np.mean(s.gh):
            s.μ=max(s.μ*s.ωd,s.lo)
        else: s.μ=s.ωa*s.μ+(1-s.ωa)*s.μ
        return s.μ

# ═════════════════════════════ 8 · helpers ═══════════════════════════════
def acc(m):
    m.eval(); c=t=0
    with torch.no_grad():
        for x,y in test_ld:
            x,y=x.to(DEV),y.to(DEV)
            c+=(m(x).argmax(1)==y).sum().item(); t+=y.size(0)
    return 100*c/t

# Collect all results
all_results = []

for split in ['iid', 'dirichlet']:
    # Compute client_idx for this split
    client_idx = [[] for _ in range(n_clients)]
    if split == 'iid':
        perm = np.random.permutation(len(train))
        for k in range(n_clients):
            client_idx[k] = perm[k*per_client:(k+1)*per_client]
    else:
        labels = np.array(train.targets)
        cls = [np.where(labels == y)[0] for y in range(10)]
        for y in range(10): np.random.shuffle(cls[y])
        ptr = [0]*10
        for k in range(n_clients):
            pk = np.random.dirichlet(alpha*np.ones(10))
            for y in range(10):
                take = int(pk[y]*per_client)
                effective_take = min(take, len(cls[y]) - ptr[y])
                client_idx[k].extend(cls[y][ptr[y]:ptr[y]+effective_take])
                ptr[y] += effective_take
        for k in range(n_clients):
            while len(client_idx[k]) < per_client:
                y = np.random.randint(10)
                if ptr[y] < len(cls[y]):
                    client_idx[k].append(cls[y][ptr[y]])
                    ptr[y] += 1
                else:
                    # Skip if class exhausted
                    pass

    clients_ds = [Subset(train, idx) for idx in client_idx]

    for cfg_idx, (E_local, B_local, u_local) in enumerate(CONFIG):
        print(f"\nRunning {split} config {cfg_idx+1}/{len(CONFIG)}: E={E_local}, B={B_local}, u={u_local}")

        # Build pools for this config (loaders depend on B_local)
        def pool(cls, *args): return [cls(ds, B_local, *args) for ds in clients_ds]
        pools={
            "FedAvg"     : pool(SGDClient),
            "FedProx"    : pool(ProxClient, μ_fixed),
            "ARU"        : pool(ARUClient),
            "REA"        : pool(SGDClient),
            "ARU-REA"    : pool(ARUClient),
            "ARU-REA-ENC": pool(ARUClient),   # same local logic, encrypted agg
        }

        models={k:TwoNN().to(DEV) for k in pools}
        best  ={k:0. for k in models}
        hits  ={k:{m:None for m in milestones} for k in models}
        acc_hist={k:[] for k in models}
        agg_times = {k: [] for k in models}  # Per-round aggregation times

        for r in tqdm(range(1,R+1),unit="round",desc="train"):
            part=random.sample(range(n_clients),k=int(C*n_clients))
            wts=torch.ones(len(part),dtype=torch.float32)/len(part)   # equal – IID

            local={}
            # —— gather local updates for every algorithm except FedProx (needs w_t) —
            for alg in ["FedAvg","REA"]:
                upd=[]
                for i in part:
                    m=copy.deepcopy(models[alg])
                    pools[alg][i].train(m, E_local=E_local, u_local=u_local)
                    upd.append(m.state_dict())
                local[alg]=upd

            # FedProx
            upd=[]
            for i in part:
                m=copy.deepcopy(models["FedProx"])
                pools["FedProx"][i].train(m, models["FedProx"], E_local=E_local, u_local=u_local)
                upd.append(m.state_dict())
            local["FedProx"]=upd

            # ARU: separate
            upd = []; μs = []
            for i in part:
                m = copy.deepcopy(models["ARU"])
                μk = pools["ARU"][i].train(m, models["ARU"], E_local=E_local, u_local=u_local); μs.append(μk)
                upd.append(m.state_dict())
            local["ARU"] = (upd, float(np.median(μs)))

            # Shared local training for ARU-REA and ARU-REA-ENC to ensure identical updates
            upd_shared = []; μs_shared = []
            for i in part:
                m = copy.deepcopy(models["ARU-REA"])  # Use ARU-REA's global model for consistency
                μk = pools["ARU-REA"][i].train(m, models["ARU-REA"], E_local=E_local, u_local=u_local)
                upd_shared.append(m.state_dict())
                μs_shared.append(μk)
            medμ_shared = float(np.median(μs_shared))
            local["ARU-REA"] = (upd_shared, medμ_shared)
            local["ARU-REA-ENC"] = (upd_shared, medμ_shared)  # Reuse same updates

            # —— aggregate & evaluate with timing ————————————————————————————
            # FedAvg
            start = time.time()
            models["FedAvg"].load_state_dict(fed_avg(local["FedAvg"], wts))
            agg_times["FedAvg"].append(time.time() - start)

            # FedProx
            start = time.time()
            models["FedProx"].load_state_dict(fed_avg(local["FedProx"], wts))
            agg_times["FedProx"].append(time.time() - start)

            # REA
            start = time.time()
            models["REA"].load_state_dict(rea(local["REA"], wts))
            agg_times["REA"].append(time.time() - start)

            # ARU (assuming fed_avg aggregation)
            upd, medμ = local["ARU"]
            start = time.time()
            models["ARU"].load_state_dict(fed_avg(upd, wts))
            agg_times["ARU"].append(time.time() - start)

            # plain ARU-REA
            upd, medμ = local["ARU-REA"]
            start = time.time()
            models["ARU-REA"].load_state_dict(rea(upd, wts))
            agg_times["ARU-REA"].append(time.time() - start)

            # encrypted ARU-REA (using secure_rea with adapted protocol)
            upd, medμ = local["ARU-REA-ENC"]
            start = time.time()
            models["ARU-REA-ENC"].load_state_dict(secure_rea(upd, wts, p, T, SCALE, DEV))
            agg_times["ARU-REA-ENC"].append(time.time() - start)

            # —— record metrics ————————————————————————————————
            for alg in models:
                a=acc(models[alg]); acc_hist[alg].append(a); best[alg]=max(best[alg],a)
                for m in milestones:
                    if hits[alg][m] is None and a>=m: hits[alg][m]=r

        # Save plot for this config
        plt.figure(figsize=(8,4))
        for alg in acc_hist:
            plt.plot(acc_hist[alg],label=alg)
        plt.xlabel("Communication round"); plt.ylabel("MNIST test accuracy (%)")
        plt.grid(alpha=.3); plt.ylim(0,100); plt.legend()
        plt.tight_layout()
        fn_png=f"curves_{split}_E{E_local}_B{'inf' if math.isinf(B_local) else B_local}_u{u_local}.png"
        plt.savefig(fn_png,dpi=250)
        plt.close()
        print("Saved   ", fn_png)

        # Collect results for this config
        for alg in models:
            avg_time = np.mean(agg_times[alg]) if agg_times[alg] else 0.0
            all_results.append({
                'Split': split,
                'E': E_local,
                'B': 'inf' if math.isinf(B_local) else B_local,
                'u': u_local,
                'Alg': alg,
                'BestAcc': f"{best[alg]:.2f}",
                'Rounds@95.0%': hits[alg][95.0],
                'Rounds@97.0%': hits[alg][97.0],
                'Rounds@98.0%': hits[alg][98.0],
                'AvgAggTime_sec': f"{avg_time:.4f}"
            })

# ═════════════════════════════ 9 · save all summary ═════════════════════════
fn_tbl = "table3_all.csv"
with open(fn_tbl, "w", newline="") as f:
    fields = ['Split', 'E', 'B', 'u', 'Alg', 'BestAcc', 'Rounds@95.0%', 'Rounds@97.0%', 'Rounds@98.0%', 'AvgAggTime_sec']
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for res in all_results:
        w.writerow(res)

print("\nAll results saved to", fn_tbl)