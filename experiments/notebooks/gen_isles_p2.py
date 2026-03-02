"""Add remaining cells to ISLES notebook."""

import json

NB_PATH = "/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/ISLES_Ischemic_Training.ipynb"
with open(NB_PATH) as f:
    nb = json.load(f)


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.split("\n")})


def code(src):
    nb["cells"].append(
        {
            "cell_type": "code",
            "metadata": {},
            "source": src.split("\n"),
            "outputs": [],
            "execution_count": None,
        }
    )


# Cell 5: Patient-level split + DataLoaders
code(
    """# Patient-level stratified split (70/15/15)
from sklearn.model_selection import train_test_split

unique_pids = sorted(patient_labels.keys())
unique_lbls = [patient_labels[p] for p in unique_pids]

train_pids, temp_pids = train_test_split(unique_pids, test_size=0.3, stratify=unique_lbls, random_state=SEED)
temp_lbls = [patient_labels[p] for p in temp_pids]
val_pids, test_pids = train_test_split(temp_pids, test_size=0.5, stratify=temp_lbls, random_state=SEED)

train_pids_set, val_pids_set, test_pids_set = set(train_pids), set(val_pids), set(test_pids)

def make_dataset(pid_set):
    idx = [i for i, p in enumerate(patient_ids) if p in pid_set]
    X = torch.tensor(all_images[idx])
    y = torch.tensor(all_labels[idx])
    return TensorDataset(X, y), y

train_ds, train_y = make_dataset(train_pids_set)
val_ds, val_y = make_dataset(val_pids_set)
test_ds, test_y = make_dataset(test_pids_set)

pos_weight = torch.tensor([(train_y == 0).sum().float() / max((train_y == 1).sum().float(), 1.0)])
print(f"Train: {len(train_ds)} slices ({len(train_pids)} patients)")
print(f"Val:   {len(val_ds)} slices ({len(val_pids)} patients)")
print(f"Test:  {len(test_ds)} slices ({len(test_pids)} patients)")
print(f"Pos weight: {pos_weight.item():.2f}")

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)"""
)

# Cell 6: Model
code(
    """# IschemicStrokeResNet50
class IschemicStrokeResNet50(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # remove fc
        self.classifier = nn.Linear(2048, 1)
        nn.init.xavier_uniform_(self.classifier.weight)

    def forward(self, x):
        feat = self.features(x).flatten(1)
        return self.classifier(feat).squeeze(-1)

model = IschemicStrokeResNet50(pretrained=True).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model: IschemicStrokeResNet50, {n_params:,} parameters")"""
)

# Cell 7: Training loop
code(
    """# Training with early stopping
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

from sklearn.metrics import roc_auc_score

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, all_y, all_p = 0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            all_y.append(y.cpu().numpy())
            all_p.append(torch.sigmoid(logits).detach().cpu().numpy())
    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    return total_loss / len(loader), auroc

history = {'train_loss': [], 'val_loss': [], 'val_auroc': [], 'lr': []}
best_auroc, best_epoch, patience_counter = 0, 0, 0
PATIENCE, MAX_EPOCHS = 5, 30

print(f"{'Epoch':>5} {'TrLoss':>8} {'VaLoss':>8} {'VaAUROC':>8} {'LR':>10}")
print('-' * 45)

for epoch in range(MAX_EPOCHS):
    t0 = time.time()
    tr_loss, _ = run_epoch(train_loader, train=True)
    va_loss, va_auroc = run_epoch(val_loader, train=False)
    scheduler.step()
    lr = optimizer.param_groups[0]['lr']

    history['train_loss'].append(round(tr_loss, 4))
    history['val_loss'].append(round(va_loss, 4))
    history['val_auroc'].append(round(va_auroc, 4))
    history['lr'].append(round(lr, 6))

    print(f"{epoch+1:>5} {tr_loss:>8.4f} {va_loss:>8.4f} {va_auroc:>8.4f} {lr:>10.6f}  ({time.time()-t0:.1f}s)")

    if va_auroc > best_auroc:
        best_auroc, best_epoch, patience_counter = va_auroc, epoch + 1, 0
        torch.save(model.state_dict(), '/kaggle/working/best_ischemic_resnet50.pth')
        print(f"  -> Saved best (AUROC={best_auroc:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

print(f"\\nBest: epoch {best_epoch}, AUROC={best_auroc:.4f}")"""
)

# Cell 8: Evaluate on test set
code(
    """# Load best model and evaluate on test set
model.load_state_dict(torch.load('/kaggle/working/best_ischemic_resnet50.pth', weights_only=True))
model.eval()

all_y, all_p = [], []
with torch.no_grad():
    for X, y in test_loader:
        X = X.to(device)
        probs = torch.sigmoid(model(X)).cpu().numpy()
        all_y.append(y.numpy())
        all_p.append(probs)

y_true = np.concatenate(all_y)
y_prob = np.concatenate(all_p)

# Bootstrap AUROC
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

test_auroc = roc_auc_score(y_true, y_prob)
n_boot = 1000
boot_aurocs = []
rng = np.random.default_rng(SEED)
for _ in range(n_boot):
    idx = rng.choice(len(y_true), len(y_true), replace=True)
    if len(np.unique(y_true[idx])) < 2:
        continue
    boot_aurocs.append(roc_auc_score(y_true[idx], y_prob[idx]))
ci_lo, ci_hi = np.percentile(boot_aurocs, [2.5, 97.5])

# Youden's J optimal threshold
fpr, tpr, thresholds = roc_curve(y_true, y_prob)
j_scores = tpr - fpr
best_idx = np.argmax(j_scores)
opt_thresh = thresholds[best_idx]
opt_sens, opt_spec = tpr[best_idx], 1 - fpr[best_idx]

y_pred = (y_prob >= opt_thresh).astype(int)
cm = confusion_matrix(y_true, y_pred)

print(f"Test AUROC: {test_auroc:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]")
print(f"Optimal threshold: {opt_thresh:.3f}")
print(f"Sensitivity: {opt_sens:.3f}, Specificity: {opt_spec:.3f}")
print(f"Confusion matrix:\\n{cm}")"""
)

# Cell 9: Visualizations
code(
    """# ROC curve
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].plot(fpr, tpr, 'b-', lw=2, label=f'ResNet-50 (AUROC={test_auroc:.3f})')
axes[0].plot([0,1], [0,1], 'k--', lw=1)
axes[0].plot(fpr[best_idx], tpr[best_idx], 'ro', ms=8)
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve - Ischemic Stroke Detection')
axes[0].legend()

# Confusion matrix
import matplotlib.colors as mcolors
im = axes[1].imshow(cm, cmap='Blues')
axes[1].set_xticks([0,1]); axes[1].set_yticks([0,1])
axes[1].set_xticklabels(['Normal', 'Ischemic']); axes[1].set_yticklabels(['Normal', 'Ischemic'])
axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('True')
axes[1].set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=14,
                     color='white' if cm[i,j] > cm.max()/2 else 'black')

# Training curves
epochs_range = range(1, len(history['val_auroc']) + 1)
axes[2].plot(epochs_range, history['val_auroc'], 'b-o', label='Val AUROC', ms=4)
axes[2].axhline(y=best_auroc, color='r', linestyle='--', alpha=0.5, label=f'Best={best_auroc:.3f}')
axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('AUROC')
axes[2].set_title('Training Progress')
axes[2].legend()

plt.tight_layout()
plt.savefig('/kaggle/working/ischemic_results.pdf', dpi=150, bbox_inches='tight')
plt.show()
print("Saved ischemic_results.pdf")"""
)

# Cell 10: Save results
code(
    """# Save results JSON
results = {
    'dataset': 'ISLES 2022',
    'model': 'IschemicStrokeResNet50',
    'n_patients': len(patient_labels),
    'n_ischemic': n_pos,
    'n_normal': n_neg,
    'n_slices': len(all_images),
    'split': {'train': len(train_pids), 'val': len(val_pids), 'test': len(test_pids)},
    'training': {
        'max_epochs': MAX_EPOCHS,
        'best_epoch': best_epoch,
        'best_val_auroc': round(best_auroc, 4),
        'total_epochs': len(history['val_auroc']),
    },
    'test_results': {
        'auroc': round(test_auroc, 4),
        'auroc_ci_lower': round(ci_lo, 4),
        'auroc_ci_upper': round(ci_hi, 4),
        'sensitivity': round(opt_sens, 4),
        'specificity': round(opt_spec, 4),
        'optimal_threshold': round(opt_thresh, 4),
        'confusion_matrix': cm.tolist(),
    },
    'history': history,
}

with open('/kaggle/working/ischemic_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Saved ischemic_results.json")
print(f"\\n=== SUMMARY ===")
print(f"ISLES 2022: {len(patient_labels)} patients, {len(all_images)} slices")
print(f"Test AUROC: {test_auroc:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]")
print(f"Sensitivity: {opt_sens:.3f}, Specificity: {opt_spec:.3f}")"""
)

with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=1)
print(f"Final notebook: {len(nb['cells'])} cells")
