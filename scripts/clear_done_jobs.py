import os
from os import path
import json

models = [
    ("schnet", "train.py", "preprocessed"),
    ("dimenetpp", "train.py", "preprocessed"),
    ("painn", "train.py", "preprocessed"),
    ("equiformerv2", "train.py", "preprocessed"),
    ("nequip", "train_nequip.py", "preprocessed"),
    ("orbspin", "train_orbspin.py", "orbspin_preprocessed"),
    ("spookynet", "train_spookynet.py", "preprocessed")
]

trainings = [
    (4000, 400, 75280),
    (10000, 1000, 75280),
    (20000, 2000, 75280),
    (40000, 4000, 75280),
    (80000, 8000, 75280),
    (200000, 20000, 75280),
    (400000, 20000, 75280),
]

for model, script, preprocessed in models:
    for n_train, n_val, n_test in trainings:
        save_dir = f"./train_results/{model}/{model}_qm9star_{n_train}"
        if path.exists(path.join(save_dir, "done")):
            os.remove(f"jobs/{model}_qm9star_{n_train}.sh")