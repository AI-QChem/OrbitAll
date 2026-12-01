import pytest
import torch
import os
import re
from glob import glob
import warnings


pytestmark = pytest.mark.integration

# Path to the preprocessed dataset directory (relative to the repo root).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(REPO_ROOT, "data", "orbitall_preprocessed")

if not os.path.isdir(DATASET_DIR):
    pytest.skip(
        f"preprocessed dataset not found at {DATASET_DIR}; "
        "skipping data-dependent tests",
        allow_module_level=True,
    )

# Regex pattern to extract dataset type and size
DATASET_PATTERN = re.compile(r'orbitall_preprocessed_(test|val|train)_(\d+)\.pt')

def get_largest_dataset(directory):
    dataset_files = glob(os.path.join(directory, "*.pt"))

    largest_datasets = {"test": None, "val": None, "train": None}
    dataset_sizes = {"test": 0, "val": 0, "train": 0}

    for file in dataset_files:
        match = DATASET_PATTERN.search(file)
        if match:
            dataset_type, dataset_size = match.groups()
            dataset_size = int(dataset_size)

            if dataset_size > dataset_sizes[dataset_type]:
                dataset_sizes[dataset_type] = dataset_size
                largest_datasets[dataset_type] = file

    return largest_datasets


def get_specific_datasets(directory, target_sizes={"test": 75280, "val": 20000, "train": 80000}):
    dataset_files = glob(os.path.join(directory, "*.pt"))
    selected_datasets = {"test": None, "val": None, "train": None}
    
    for file in dataset_files:
        match = DATASET_PATTERN.search(file)
        if match:
            dataset_type, dataset_size = match.groups()
            dataset_size = int(dataset_size)
            
            if dataset_size == target_sizes.get(dataset_type):
                selected_datasets[dataset_type] = file
    
    return selected_datasets


def extract_names(file_path):
    if not file_path:
        return set()

    dataset = torch.load(file_path, weights_only=False)

    # Extract names safely, assuming each entry has a 'name' key
    return {entry['name'].split("_", 1)[1].split("-")[0] for entry in dataset['data'] if 'name' in entry}


@pytest.mark.parametrize("directory", [DATASET_DIR])
def test_no_overlap_between_datasets(directory, request):
    """
    Test that there is no overlap between the largest test, val, and train datasets.
    If a dataset is missing, it raises a warning instead of failing.
    """
    if request.config.getoption("--fast"):
        pytest.skip("Skipping data overlap test in fast mode")
    
    if request.config.getoption("--full"):
        selected_datasets = get_largest_dataset(directory)
    else:
        selected_datasets = get_specific_datasets(directory)
    missing_datasets = [key for key, value in selected_datasets.items() if value is None]
    
    if missing_datasets:
        warnings.warn(f"Missing dataset(s): {', '.join(missing_datasets)} in directory {directory}", UserWarning)
    
    available_datasets = {k: v for k, v in selected_datasets.items() if v is not None}
    
    if len(available_datasets) < 2:
        warnings.warn("Not enough datasets available to check for overlap. Skipping test.", UserWarning)
        return

    dataset_names = {k: extract_names(v) for k, v in available_datasets.items()}
    keys = list(dataset_names.keys())

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlap = dataset_names[keys[i]].intersection(dataset_names[keys[j]])
            assert not overlap, f"Overlap detected between {keys[i]} and {keys[j]} datasets with len: {len(overlap)}"