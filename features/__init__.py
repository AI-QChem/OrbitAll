from .. import ROOT
import numpy as np

FEATURES_ROOT = f"{ROOT}/features"

angular_momentums = [
    np.array(x.split()).astype(int)
    for x in open(f"{FEATURES_ROOT}/shell_l").readlines()
]  # 0 means s, 1 means p, 2 means d, etc
angular_momentum_dict = dict(zip(np.arange(36) + 1, angular_momentums))

hardnesses = np.loadtxt(f"{FEATURES_ROOT}/hardness")

elements_atomnumber_dict = dict(
    zip(np.loadtxt(f"{FEATURES_ROOT}/elements", dtype=str), np.arange(118) + 1)
)
