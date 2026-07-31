import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

from tqdm import tqdm
import coremltools as ct

# =========================
# CLI / CONFIG
# =========================
parser = argparse.ArgumentParser(
    description="Treina um MobileNetV3 e exporta o classificador para Core ML."
)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=Path(__file__).resolve().parent / "dataset" / "train",
    help="Pasta ImageFolder com uma subpasta por classe.",
)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(__file__).resolve().parent / "outputs",
)
parser.add_argument("--epochs", type=int, default=15)
args = parser.parse_args()

DATA_DIR = args.data_dir.expanduser().resolve()
OUTPUT_DIR = args.output_dir.expanduser().resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = args.epochs
LR = 3e-4
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.2
SEED = 42
NUM_WORKERS = 0  # macOS: evita travas

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

random.seed(SEED)
torch.manual_seed(SEED)

# =========================
# DATA
# =========================
train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
])

val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

assert DATA_DIR.exists(), f"Pasta não encontrada: {DATA_DIR}"
dataset = datasets.ImageFolder(root=str(DATA_DIR), transform=train_tfms)
class_names = dataset.classes
num_classes = len(class_names)
n_total = len(dataset)
assert num_classes >= 2, "Precisa ≥2 classes"
assert n_total > 0, f"Nenhuma imagem encontrada em {DATA_DIR}"

n_val = max(1, int(n_total * VAL_SPLIT))
n_train = max(1, n_total - n_val)
train_set, val_set = random_split(
    dataset, [n_train, n_val], generator=torch.Generator().manual_seed(SEED)
)
# aplicar val_tfms
val_set.dataset = datasets.ImageFolder(root=str(DATA_DIR), transform=val_tfms)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

print(f"Classes: {class_names}")
print(f"Imagens: total={n_total} | train={len(train_set)} | val={len(val_set)}")

# =========================
# MODEL
# =========================
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print("Device:", device)

m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
in_feats = m.classifier[-1].in_features
m.classifier[-1] = nn.Linear(in_feats, num_classes)
m = m.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

def run_epoch(loader, train=True):
    m.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    mean = torch.tensor(MEAN, device=device).view(1,3,1,1)
    std  = torch.tensor(STD,  device=device).view(1,3,1,1)
    for x, y in tqdm(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        x = (x - mean) / std
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = m(x)
        loss = criterion(logits, y)
        if train:
            loss.backward(); optimizer.step()
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        loss_sum += loss.item() * y.size(0)
    acc = correct/total if total else 0.0
    return loss_sum/max(1,total), acc

best_val_acc = -1.0
best_path = OUTPUT_DIR / "best_mobilenetv3_small.pt"
last_path = OUTPUT_DIR / "last_mobilenetv3_small.pt"

for epoch in range(1, EPOCHS+1):
    print(f"\nEpoch {epoch}/{EPOCHS}")
    tr_loss, tr_acc = run_epoch(train_loader, True)
    with torch.no_grad():
        va_loss, va_acc = run_epoch(val_loader, False)
    lr_sched.step()
    print(f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.3f}  val_loss={va_loss:.4f}  val_acc={va_acc:.3f}")

    # sempre salva o last
    torch.save({"state_dict": m.state_dict(), "class_names": class_names, "img_size": IMG_SIZE}, last_path)
    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save({"state_dict": m.state_dict(), "class_names": class_names, "img_size": IMG_SIZE}, best_path)
        print(f"✔️ Melhor até agora salvo: {best_path} (val_acc={va_acc:.3f})")

# =========================
# EXPORTAR PARA CORE ML (ML Program => .mlpackage)
# =========================

# Wrapper que incorpora a normalização dentro do modelo
class NormalizeWrapper(nn.Module):
    def __init__(self, backbone, mean, std):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor(std).view(1,3,1,1))
    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.backbone(x)

# Escolhe qual checkpoint exportar (best se existir, senão last)
ckpt_path = best_path if best_path.exists() else last_path
print("Usando para export:", ckpt_path)
ckpt = torch.load(ckpt_path, map_location="cpu")

# Recarrega pesos e força CPU para evitar erro MPS (CPU vs GPU)
m.load_state_dict(ckpt["state_dict"])
m.eval().to("cpu")

wrapped = NormalizeWrapper(m, MEAN, STD).eval().to("cpu")
example_input = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)  # tensor no CPU

# Trace e conversão para Core ML (ML Program)
ts = torch.jit.trace(wrapped, example_input)
mlmodel = ct.convert(
    ts,
    inputs=[ct.ImageType(name="image",
                         shape=example_input.shape,
                         color_layout="RGB",
                         scale=1/255.0)],
    classifier_config=ct.ClassifierConfig(class_labels=class_names),
    compute_units=ct.ComputeUnit.ALL,
    minimum_deployment_target=ct.target.iOS15,  # ML Program
    # convert_to="neuralnetwork",  # <- use esta linha (e comente a de cima) se quiser gerar .mlmodel antigo
)

# Para ML Program, salve como .mlpackage
coreml_path = OUTPUT_DIR / "PessoaCelularCadernoGarrafa.mlpackage"
mlmodel.save(str(coreml_path))
print(f"🎉 Core ML salvo em: {coreml_path}")
