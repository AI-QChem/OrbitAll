import argparse

def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default_config.json")
    args = parser.parse_args()
    
    if args.save_dir is None:
        raise ValueError("save_dir is not set")
    
    return args
