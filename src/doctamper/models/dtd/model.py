import os
import sys
import __main__
import torch
import torch.nn as nn
import timm.layers as timm_layers

# Tích hợp đủ 5 bản vá tương thích để chạy độc lập ngoài notebook
sys.modules["timm.models.layers"] = timm_layers
sys.modules["timm.models.layers.drop"] = timm_layers

def build_dtd_model(repo_dir="/content/DocTamper"):
    for p in [repo_dir, os.path.join(repo_dir, "models")]:
        if p not in sys.path and os.path.exists(p):
            sys.path.append(p)
    import models.swins as swins
    for k, v in vars(swins).items():
        if not k.startswith("_") and not hasattr(__main__, k):
            setattr(__main__, k, v)
    from models.dtd import seg_dtd
    model = seg_dtd("", 2)
    for m in model.modules():
        if isinstance(m, nn.GELU) and not hasattr(m, "approximate"):
            m.approximate = "none"
        if type(m).__name__ == "DropPath" and not hasattr(m, "scale_by_keep"):
            m.scale_by_keep = True
    return model
