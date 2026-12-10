def build_model(name):
    if name == "physnet":
        from models.physnet import PhysNet
        return PhysNet()

    if name == "rhythmformer":
        from models.rhythmformer import MainRhythmFormer
        return MainRhythmFormer()

    raise ValueError(f"Unknown architecture: {name}")