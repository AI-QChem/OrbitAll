## Training OrbitAll Model

This example shows how to train an OrbitAll model.

### Data Preparation

In this example, we use the "qm9star_10K_1K_2K.hdf5" file in the `orbitall_data.zip` file that can be downloaded from [here](https://data.caltech.edu/records/n0y12-hzn21). In practice, you can create your own dataset using the `01_create_orbital_features` example code.

### Training

The training is done using the `train.py` script. The script is configured using a JSON file. An example JSON file is given in `orbitall_qm9star_example.json`.

To run the training, use the following command:

```bash
python ../../train.py --config orbitall_qm9star_example.json
```

or just

```bash
bash run_train.sh
```

For the 10K_1K_2K dataset, it is expected to take ~ 1 hour to train the model with an RTX 4090.


