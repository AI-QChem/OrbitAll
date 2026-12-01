# Training configurations for the models in the paper

Run each configuration with `python train.py --config-file <config>`, except the OMol25 pretraining, which uses
the shard-streaming trainer (`python train_shard_stream.py --config-file <config>`). Data paths are relative
placeholders (`./data/...`); point them to your copies of the preprocessed data.

| Folder | Paper item | Contents |
|---|---|---|
| `qm9star_energy/<model>/` | Fig. 3A, Fig. 5, Fig. 4A (Δ curves) | 8 architectures × 7 training sizes (4K, 10K, 20K, 40K, 80K, 200K, 400K), delta learning on B3LYP-D3(BJ)/6-311+G(d,p) total energies. Test set: 75,280 molecules. |
| *(same files)* + `--delta-learning false` | Fig. 4A (direct-learning curves), Fig. 4B, Fig. 5C | Direct-learning baselines use the same configurations with delta learning switched off. |
| `qm9star_homo_lumo/<property>/<model>/` | Fig. 3B | HOMO/LUMO (α, β) of radicals; training sizes 10K–100K; test set: 20,000 radicals. |
| `qm9star_homo_lumo/orbitall/` | Fig. 3B (OrbitAll) | OrbitAll template; set the property label and training size as in the baseline files. |
| `hessian_qm9/` | Fig. 6 | OrbitAll on Hessian QM9 (4 solvents). |
| `qmspin/` | Supplementary Section 2.5 | OrbitAll on QMSpin. |
| `omol25/` | OMol25 results, base model for Fig. 2 | OrbitAll-OMol25-4M pretraining (g-xTB features, streamed shards). |
| `t1x_solv/` | Fig. 2, Supplementary Figs 5-8 | Fine-tuning of OrbitAll-OMol25-4M on T1x-Solv. |

## Provenance

- `qm9star_energy/` and `qm9star_homo_lumo/` (baselines), `hessian_qm9/`, `qmspin/` and the OrbitAll HOMO/LUMO
  template are the configuration files used for the paper, recovered from the project's development repository
  (`orbnet`-era file names `orbspin_*` renamed to `orbitall_*`). Absolute cluster paths were replaced by `./data/<file>`.
- `omol25/orbitall_omol25_4M_pretrain.json` is the development configuration whose model and data settings match the
  released OrbitAll-OMol25-4M checkpoint in every entry. Its optimizer settings (learning rate 0.0008, 200,000 warm-up
  steps of 2,375,680) agree with Supplementary Table 1 ('Large'). The script that converted the OMol25 g-xTB features
  into the memory-mapped shards read by `train_shard_stream.py` was lost with a decommissioned computing system and is
  not included. The shard format (one folder per shard with `pos.npy`, `z.npy`, `charge.npy`, `spin.npy`, `label.npy`,
  `base_label.npy`, `forces.npy`, `ao_in_content.npy`, `ao_in_mask.npy`, `atom_f.npy`, `verlet_mask.npy`,
  `unit_vec.npy`, `n_atoms.npy`, `ao_in_content_lengths.npy`) is defined by `open_shard_mmap` in
  `src/orbitall/util/stream.py`. The pretrained model is in the Zenodo record.
- `t1x_solv/orbitall_t1xsolv_finetune.json` is **reconstructed**:
  - Model, data and shift settings: from the released OrbitAll-T1xSolv checkpoint.
  - Learning rate (0.0008) and number of epochs (150): from Supplementary Section 1.4.
  - Remaining optimizer settings: from the project's earlier T1x-Solv fine-tuning configuration. **The warm-up length
    (`warmup_epoch`) used for the final model was not recorded.**
  - The composition-based train/validation/test assignment (150/10/11 compositions) was not retained, so the data
    file names `./data/t1x_solv_{train,val,test}.h5` are placeholders. The full dataset is in the Zenodo record.
