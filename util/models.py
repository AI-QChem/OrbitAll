def get_model(args):
    model_name = args.model.pop("name").lower()
    if model_name in ["orbspin", "orbnet_equi", "orbnetequi"]:
        from models.wrappers import OrbSpinWrapper
        from models.orbspin.config import AOConfig
        model = OrbSpinWrapper(AOConfig.parse_obj(args.model))
    elif model_name in ["equiformer_v2", "equiformerv2"]:
        from models.wrappers import EquiformerV2Wrapper
        model = EquiformerV2Wrapper(**args.model)
    elif model_name == "schnet":
        from models.wrappers import SchNetWrapper
        model = SchNetWrapper(**args.model)
    elif model_name == "painn":
        from models.wrappers import PaiNNWrapper
        model = PaiNNWrapper(**args.model)
    elif model_name == "allegro":
        model = None
        # from models.geom3D.models.Allegro.model import model_from_config
        # model = model_from_config(config=args.model, initialize=True)
    elif model_name in ["dimenetpp", "dimenetplusplus", "dimenet++"]:
        from models.wrappers import DimeNetPlusPlusWrapper
        model = DimeNetPlusPlusWrapper(**args.model)
    elif model_name == "spookynet":
        from models.wrappers import SpookyNetWrapper
        model = SpookyNetWrapper(**args.model)
    else:
        raise ValueError(f"Unknown model: {args.model}.")
    
    return model