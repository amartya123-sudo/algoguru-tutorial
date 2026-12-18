def validate(namespace):
    enc = namespace.get("num_encoder_layers")
    dec = namespace.get("num_decoder_layers")
    dim = namespace.get("d_model")
    vsize = namespace.get("vocab_size")
    params = namespace.get("num_params")

    assert enc == 6, f"num_encoder_layers must be 6, got {enc}."
    assert dec == 6, f"num_decoder_layers must be 6, got {dec}."
    assert dim == 512, f"d_model must be 512, got {dim}."
    assert vsize == 32128, f"vocab_size must be 32128, got {vsize}."
    assert isinstance(params, int) and params > 50_000_000, "num_params must be greater than 50 million."
    return "Great! T5 architecture and configurations inspected."
