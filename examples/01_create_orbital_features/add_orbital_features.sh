#!/bin/bash

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.local/lib/x86_64-linux-gnu/

python add_xtb_features.py --hdf5 qm9star_example.hdf5