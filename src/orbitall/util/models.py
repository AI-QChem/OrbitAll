def get_model(args):
    model_name = args.model["name"].lower()
    args.model["model_name"] = model_name
    for option in ["elementwise_shift", "charge_shift", "freeze_shifts", "normalize_label", "solvents"]:
        if option in args:
            args.model[option] = getattr(args, option)

    if model_name in ["orbitall", "orbnet_equi", "orbnetequi"]:
        from orbitall.models.wrappers import OrbitAllWrapper
        from orbitall.models.orbitall.config import AOConfig
        model = OrbitAllWrapper(AOConfig.parse_obj(args.model), **args.model)
    elif model_name in ["equiformer_v2", "equiformerv2"]:
        from orbitall.models.wrappers import EquiformerV2Wrapper
        model = EquiformerV2Wrapper(**args.model)
    elif model_name == "schnet":
        from orbitall.models.wrappers import SchNetWrapper
        model = SchNetWrapper(**args.model)
    elif model_name == "painn":
        from orbitall.models.wrappers import PaiNNWrapper
        model = PaiNNWrapper(**args.model)
    elif model_name == "nequip":
        from orbitall.models.wrappers import NequIPWrapper
        model = NequIPWrapper(**args.model)
    elif model_name in ["dimenetpp", "dimenetplusplus", "dimenet++"]:
        from orbitall.models.wrappers import DimeNetPlusPlusWrapper
        model = DimeNetPlusPlusWrapper(**args.model)
    elif model_name == "spookynet":
        from orbitall.models.wrappers import SpookyNetWrapper
        model = SpookyNetWrapper(**args.model)
    elif model_name == "spherenet":
        from orbitall.models.wrappers import SphereNetWrapper
        model = SphereNetWrapper(**args.model)
    else:
        raise ValueError(f"Unknown model: {args.model}.")
    
    return model