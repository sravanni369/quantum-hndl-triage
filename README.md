# Quantum HNDL Risk Triage 🔐

**A PyTorch model scored 100% on training data and missed every single CRITICAL asset.**
`207 / 207` under-triaged. Here is why that happened, and why it matters for banks.

## The problem

The HKMA report *["Quantum Preparedness of Hong Kong's Banking Sector"](https://www.hkma.gov.hk/) (July 2026)*
sets out two facts:

1. Post-Quantum Cryptography migration should complete between **2030 and 2035**, with
   planning and discovery done by 2028.
2. The threat is live **today** through **Harvest Now, Decrypt Later (HNDL)** — an adversary
   records encrypted traffic now and decrypts it once a Cryptographically Relevant Quantum
   Computer (CRQC) exists.

A bank has thousands of cryptographic assets and cannot migrate them all at once, so the
real question is triage: **which systems go first?**

The established rule is **Mosca's Inequality**:

```
if (data shelf-life) + (migration time) > (years until CRQC)
    you are already too late
```

## The experiment

Train a classifier to sort assets into LOW / MEDIUM / HIGH / CRITICAL, using Mosca's
Inequality as ground truth. Then split the data the way reality splits it:

- **Train** on assets whose secrets must last **1–7 years**
- **Test** on assets whose secrets must last **8–15 years** — never seen in training

Long-lived secrets (mortgage files, KYC records, health data) are exactly where HNDL bites
hardest. So the unseen slice is the one that counts.

Model: `6 → 64 → 32 → 4` MLP, Adam, 1500 epochs, CPU, a few seconds.

## The result

```
epoch 1500 | loss 0.0000 | train acc 100.0% | unseen long-life acc 47.3%

SHORT SHELF LIFE (1-7 yrs) - trained on
  LOW       n=2752  recall 100.0%
  MEDIUM    n= 889  recall 100.0%
  HIGH      n= 359  recall 100.0%
  CRITICAL  n=   0            <-- note this

LONG SHELF LIFE (8-15 yrs) - never seen
  LOW       n= 477  recall  32.9%
  MEDIUM    n=  52  recall 100.0%
  HIGH      n= 264  recall 100.0%
  CRITICAL  n= 207  recall   0.0%   <-- every one missed
```

**Perfect training accuracy. Zero CRITICAL recall.**

## Why

Look at the training set: `CRITICAL n=0`. With a shelf life capped at 7 years, no asset can
push `shelf_life + migration` far enough past the 9-year CRQC horizon to qualify as CRITICAL.
The class never appeared, so the model never learned it existed — and a softmax over four
classes will happily never emit the fourth.

Every CRITICAL asset got labelled HIGH instead. That is **under-triage**: the bank is told to
defer a system that Mosca's Inequality says is already past the point of safety.

```
  shelf  migr  vuln  inet |    truth predicted
     11     6     1     1 | CRITICAL      HIGH
     14     6     1     0 | CRITICAL      HIGH
     12     3     1     1 | CRITICAL      HIGH
```

## The takeaway

A model cannot warn you about a category it has never been shown. In risk triage the rare
class *is* the point, so a training set drawn from business-as-usual will be structurally
blind to the tail — and it will still report 100% accuracy while being blind.

Concretely, if you build this: sample the training set across the **full** shelf-life range,
not the range your current inventory happens to occupy, and always report per-class recall
rather than overall accuracy. Overall accuracy here was a respectable-looking 47% while the
class that mattered sat at zero.

## Run it

```bash
pip install torch
python quantum_hndl_triage.py
```

Fixed seed (`42`), CPU only. Full unedited output in [`run_log.txt`](run_log.txt).

## Honest scope

The **data is synthetic** and generated inside the script — no bank inventory is used or
implied. What comes from the HKMA report is the 2030–2035 migration window, the HNDL
mechanism, and the fact that triage is the operational problem. Mosca's Inequality is a
long-established framework in the PQC community, not something invented here. The labels are
that rule applied to generated assets, so this demonstrates a **modelling failure mode**, not
a measurement of any real institution's exposure.
