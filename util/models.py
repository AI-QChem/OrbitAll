def get_model(args):
    model_name = args.model["name"].lower()
    if model_name in ["orbitall", "orbnet_equi", "orbnetequi"]:
        from models.wrappers import OrbitAllWrapper
        from models.orbitall.config import AOConfig
        model = OrbitAllWrapper(AOConfig.parse_obj(args.model), **args.model)
    elif model_name in ["equiformer_v2", "equiformerv2"]:
        from models.wrappers import EquiformerV2Wrapper
        model = EquiformerV2Wrapper(**args.model)
    elif model_name == "schnet":
        from models.wrappers import SchNetWrapper
        model = SchNetWrapper(**args.model)
    elif model_name == "painn":
        from models.wrappers import PaiNNWrapper
        model = PaiNNWrapper(**args.model)
    elif model_name == "nequip":
        from models.wrappers import NequIPWrapper
        model = NequIPWrapper(**args.model)
    elif model_name in ["dimenetpp", "dimenetplusplus", "dimenet++"]:
        from models.wrappers import DimeNetPlusPlusWrapper
        model = DimeNetPlusPlusWrapper(**args.model)
    elif model_name == "spookynet":
        from models.wrappers import SpookyNetWrapper
        model = SpookyNetWrapper(**args.model)
    elif model_name == "spherenet":
        from models.wrappers import SphereNetWrapper
        model = SphereNetWrapper(**args.model)
    else:
        raise ValueError(f"Unknown model: {args.model}.")
    
    return model