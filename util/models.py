
def get_model(args):
    model_name = args.model.pop("name").lower()
    if model_name in ["orbspin", "orbnet_equi", "orbnetequi"]:
        from models.orbspin.model import MolModel
        from models.orbspin.config import AOConfig
        model = MolModel(AOConfig.parse_obj(args.model))
    elif model_name in ["equiformer_v2", "equiformerv2"]:
        from models.equiformer_v2.equiformer_v2_qm9 import EquiformerV2_QM9
        model = EquiformerV2_QM9(None, None, None, **args.model)
    elif model_name == "schnet":
        from models.geom3D.models.ModelWrappers import SchNetWrapper
        model = SchNetWrapper(**args.model)
    elif model_name == "painn":
        from models.geom3D.models.ModelWrappers import PaiNNWrapper
        model = PaiNNWrapper(**args.model)
    elif model_name == "allegro":
        model = None
        # from models.geom3D.models.Allegro.model import model_from_config
        # model = model_from_config(config=args.model, initialize=True)
    elif model_name in ["dimenetpp", "dimenetplusplus", "dimenet++"]:
        from models.geom3D.models.ModelWrappers import DimeNetPlusPlusWrapper
        model = DimeNetPlusPlusWrapper(**args.model)
    elif model_name == "spookynet":
        from models.spookynet.spookynet_wrapper import SpookyNetWrapper
        model = SpookyNetWrapper(**args.model)
    else:
        raise ValueError(f"Unknown model: {args.model}.")
    
    return model