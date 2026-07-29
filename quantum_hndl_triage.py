"""Quantum HNDL Risk Triage — can a neural network learn Mosca's Inequality?

Context (HKMA, "Quantum Preparedness of Hong Kong's Banking Sector", July 2026):
banks must complete Post-Quantum Cryptography migration between 2030 and 2035, with
planning and discovery done by 2028. The live threat today is Harvest Now, Decrypt
Later (HNDL) - an adversary records encrypted traffic now and decrypts it once a
Cryptographically Relevant Quantum Computer (CRQC) exists.

That makes triage the real problem: a bank has thousands of cryptographic assets and
cannot migrate them all at once. Which go first?

The established rule is Mosca's Inequality:

    if (data shelf-life) + (migration time) > (years until CRQC), you are already late

This script trains a small PyTorch classifier to triage assets into
LOW / MEDIUM / HIGH / CRITICAL priority, using Mosca's Inequality as ground truth.

The experiment that matters:
  * TRAIN on assets whose secrets must last 1-7 years
  * TEST on assets whose secrets must last 8-15 years - never seen in training

Long-lived secrets (mortgage records, KYC files, health data) are exactly where HNDL
bites hardest, so an honest report of accuracy on that unseen slice is the whole point.

Data is SYNTHETIC and generated below - no bank inventory is used or implied.
The 2030-2035 window and the HNDL mechanism come from the HKMA report; the asset
records do not.

Run:  python quantum_hndl_triage.py
CPU only, a few seconds.
"""

import torch
import torch.nn as nn

SEED = 42
YEARS_TO_CRQC = 9.0  # planning assumption: CRQC ~2035, report published 2026
EPOCHS = 1500
LR = 0.01

CLASSES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# feature order, kept explicit so the printout is readable
FEATURES = [
    "shelf_life_years",      # how long the data must stay confidential
    "migration_years",       # how long this system takes to move to PQC
    "quantum_vulnerable",    # 1 = RSA/ECC (breakable by Shor), 0 = AES-256 symmetric
    "internet_facing",       # 1 = interceptable traffic today
    "data_sensitivity",      # 1-5
    "system_criticality",    # 1-5
]


def mosca_label(shelf_life: float, migration: float, vulnerable: int,
                internet_facing: int) -> int:
    """Ground-truth priority from Mosca's Inequality.

    Symmetric crypto (AES-256) is not broken by Shor's algorithm, so a non-vulnerable
    asset is never HNDL-critical regardless of shelf life.
    """
    if not vulnerable:
        return 0  # LOW

    gap = shelf_life + migration - YEARS_TO_CRQC

    # HNDL only applies if the traffic can actually be captured now
    if not internet_facing:
        gap -= 3.0

    if gap > 5:
        return 3  # CRITICAL - secrets expire long after CRQC arrives
    if gap > 0:
        return 2  # HIGH - already past the Mosca threshold
    if gap > -4:
        return 1  # MEDIUM - little slack left
    return 0      # LOW


def make_assets(n: int, shelf_lo: int, shelf_hi: int, gen: torch.Generator):
    """Generate n synthetic cryptographic assets with shelf life in [shelf_lo, shelf_hi]."""
    shelf = torch.randint(shelf_lo, shelf_hi + 1, (n,), generator=gen).float()
    migration = torch.randint(1, 8, (n,), generator=gen).float()
    vulnerable = torch.randint(0, 2, (n,), generator=gen).float()
    internet = torch.randint(0, 2, (n,), generator=gen).float()
    sensitivity = torch.randint(1, 6, (n,), generator=gen).float()
    criticality = torch.randint(1, 6, (n,), generator=gen).float()

    x = torch.stack([shelf, migration, vulnerable, internet, sensitivity, criticality], dim=1)
    y = torch.tensor([
        mosca_label(float(shelf[i]), float(migration[i]), int(vulnerable[i]), int(internet[i]))
        for i in range(n)
    ])
    return x, y


def normalise(x: torch.Tensor) -> torch.Tensor:
    """Scale each column into roughly [0, 1] so training is stable."""
    scale = torch.tensor([15.0, 8.0, 1.0, 1.0, 5.0, 5.0])
    return x / scale


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(len(FEATURES), 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, len(CLASSES)),
    )


def class_report(y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
    """Per-class recall, printed plainly."""
    for c, name in enumerate(CLASSES):
        mask = y_true == c
        n = int(mask.sum())
        if n == 0:
            print(f"  {name:9s} n=0")
            continue
        hit = int((y_pred[mask] == c).sum())
        print(f"  {name:9s} n={n:4d}  correct {hit:4d}  recall {hit / n * 100:5.1f}%")


def main() -> None:
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)

    # short-lived secrets: what the model gets to learn from
    x_train_raw, y_train = make_assets(4000, 1, 7, gen)
    # long-lived secrets: never seen, and where HNDL hurts most
    x_test_raw, y_test = make_assets(1000, 8, 15, gen)

    x_train = normalise(x_train_raw)
    x_test = normalise(x_test_raw)

    model = build_model()
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    print("=" * 68)
    print("  QUANTUM HNDL RISK TRIAGE - learning Mosca's Inequality")
    print(f"  years to CRQC assumed: {YEARS_TO_CRQC:.0f}  (HKMA window 2030-2035)")
    print(f"  train: {len(y_train)} assets, shelf life 1-7 yrs")
    print(f"  test:  {len(y_test)} assets, shelf life 8-15 yrs (UNSEEN)")
    print(f"  model: 6 -> 64 -> 32 -> 4 | epochs {EPOCHS} | CPU")
    print("=" * 68)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimiser.zero_grad()
        logits = model(x_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimiser.step()

        if epoch % 150 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                tr = (logits.argmax(1) == y_train).float().mean().item()
                te = (model(x_test).argmax(1) == y_test).float().mean().item()
            print(f"epoch {epoch:4d} | loss {loss.item():.4f} | "
                  f"train acc {tr * 100:5.1f}% | unseen long-life acc {te * 100:5.1f}%")

    model.eval()
    with torch.no_grad():
        pred_train = model(x_train).argmax(1)
        pred_test = model(x_test).argmax(1)

    print("\nSHORT SHELF LIFE (1-7 yrs) - the distribution it trained on")
    class_report(y_train, pred_train)

    print("\nLONG SHELF LIFE (8-15 yrs) - never seen in training")
    class_report(y_test, pred_test)

    # the operationally dangerous error: calling a CRITICAL asset safe
    crit = y_test == 3
    missed = int((pred_test[crit] != 3).sum())
    print(f"\nCRITICAL assets in the unseen set: {int(crit.sum())}")
    print(f"  under-triaged (not called CRITICAL): {missed}")

    under = int((pred_test < y_test).sum())
    over = int((pred_test > y_test).sum())
    print(f"\nUnseen-set error direction: {under} under-triaged, {over} over-triaged")
    print("Under-triage is the expensive direction: a bank defers a system that")
    print("Mosca's Inequality says is already past the point of safety.")

    print("\nWorked examples from the unseen set:")
    print(f"  {'shelf':>5} {'migr':>5} {'vuln':>5} {'inet':>5} | {'truth':>8} {'predicted':>9}")
    for i in range(8):
        row = x_test_raw[i]
        print(f"  {row[0]:5.0f} {row[1]:5.0f} {row[2]:5.0f} {row[3]:5.0f} | "
              f"{CLASSES[int(y_test[i])]:>8} {CLASSES[int(pred_test[i])]:>9}")


if __name__ == "__main__":
    main()
