

def get_model(args):
    model_name = args.model["name"]
    if model_name == "orbspin":
        from qcm_ml.orbnet_equi.model import MolModel
        config = get_orbspin_config(args)
        model = MolModel(config)
    elif model_name == "equiformer_v2":
        from equiformer_v2.nets.equiformer_v2.equiformer_v2_qm9 import EquiformerV2_QM9
        hyperparams = args.model
        model = EquiformerV2_QM9(
            None, None, None, # not used
            use_pbc=hyperparams["use_pbc"],
            regress_forces=hyperparams["regress_forces"],
            otf_graph=hyperparams["otf_graph"],
            max_neighbors=hyperparams["max_neighbors"],
            max_radius=hyperparams["max_radius"],
            max_num_elements=hyperparams["max_num_elements"],
            
            num_layers=hyperparams["num_layers"],
            sphere_channels=hyperparams["sphere_channels"],
            attn_hidden_channels=hyperparams["attn_hidden_channels"],
            num_heads=hyperparams["num_heads"],
            attn_alpha_channels=hyperparams["attn_alpha_channels"],
            attn_value_channels=hyperparams["attn_value_channels"],
            ffn_hidden_channels=hyperparams["ffn_hidden_channels"],
            
            norm_type=hyperparams["norm_type"],
            
            lmax_list=hyperparams["lmax_list"],
            mmax_list=hyperparams["mmax_list"],
            grid_resolution=hyperparams["grid_resolution"],
            
            num_sphere_samples=hyperparams["num_sphere_samples"],
            
            edge_channels=hyperparams["edge_channels"],
            use_atom_edge_embedding=hyperparams["use_atom_edge_embedding"],
            share_atom_edge_embedding=hyperparams["share_atom_edge_embedding"],
            distance_function=hyperparams["distance_function"],
            num_distance_basis=hyperparams["num_distance_basis"],
            
            attn_activation=hyperparams["attn_activation"],
            use_s2_act_attn=hyperparams["use_s2_act_attn"],
            use_attn_renorm=hyperparams["use_attn_renorm"],
            ffn_activation=hyperparams["ffn_activation"],
            use_gate_act=hyperparams["use_gate_act"],
            use_grid_mlp=hyperparams["use_grid_mlp"],
            use_sep_s2_act=hyperparams["use_sep_s2_act"],
            
            alpha_drop=hyperparams["alpha_drop"],
            drop_path_rate=hyperparams["drop_path_rate"],
            proj_drop=hyperparams["proj_drop"],
            weight_init=hyperparams["weight_init"],
        )
    else:
        raise ValueError(f"Unknown model: {args.model}.")
    
    return model