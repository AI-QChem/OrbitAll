# OrbSpin-baselines

## Environment Setup
Run setup_env.sh to install the necessary packages.
```bash
bash setup_env.sh
```

If torch-gauge throws an error, fix the following typo:
`torch-gauge/torch_gauge/o3/spherical.py` -> line 396 -> `if mode == "uest":` -> `elif mode == "uest":`

## Testing
Run the following command to test the environment setup:
```bash
pytest tests
```

## Citation
If this repository is useful for your research, please consider citing the relevant works:

**QM9star Dataset:**
```bibtex
@article{qm9star,
    author = {Schreiner, H., Klein, L., Stöhr, M., Brandstetter, M. T., Westermayr, J., & Gastegger, M.},
    title = {{QM9star: A Dataset for Machine Learning in Quantum Chemistry Beyond Equilibrium}},
    journal = {Scientific Data},
    year = {2024},
    url = {https://www.nature.com/articles/s41597-024-03933-6}
}
```

**Geom3D:**
```bibtex
@article{liu2023symmetry,
    title={Symmetry-Informed Geometric Representation for Molecules, Proteins, and Crystalline Materials},
    author={Liu, Shengchao and Du, Weitao and Li, Yanjing and Li, Zhuoxinran and Zheng, Zhiling and Duan, Chenru and Ma, Zhiming and Yaghi, Omar and Anandkumar, Anima and Borgs, Christian and others},
    journal={arXiv preprint arXiv:2306.09375},
    year={2023}
}
```

**SpookyNet:**
```bibtex
@article{spookynet,
    author = {Unke, O. T., Chmiela, S., Gastegger, M., Schütt, K. T., Sauceda, H. E., & Müller, K. R.},
    title = {{Spookynet: Learning Force Fields with Electronic Degrees of Freedom and Nonlocal Effects}},
    journal = {Nature Communications},
    volume = {12},
    number = {1},
    pages = {1-14},
    year = {2021}
}
```

**EquiformerV2:**
```bibtex
@inproceedings{equiformer_v2,
    title={{EquiformerV2: Improved Equivariant Transformer for Scaling to Higher-Degree Representations}}, 
    author={Yi-Lun Liao and Brandon Wood and Abhishek Das* and Tess Smidt*},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2024},
    url={https://openreview.net/forum?id=mCOBKZmrzD}
}
```
