"""模型注册表。新增主干:写好 nn.Module(forward 返回 logits 张量或含 'logits' 的 dict),在 MODELS 里注册。"""
from .daest import DAESTClassifier
from .eegnet import EEGNet

MODELS = {"eegnet": EEGNet, "daest": DAESTClassifier}


def build_model(model_cfg: dict, n_chans: int, n_times: int, n_classes: int):
    cfg = dict(model_cfg)
    name = cfg.pop("name").lower()
    if name not in MODELS:
        raise ValueError(f"unknown model {name}; available: {list(MODELS)}")
    return MODELS[name](n_chans=n_chans, n_times=n_times, n_classes=n_classes, **cfg)
