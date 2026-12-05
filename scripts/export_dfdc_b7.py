"""Export the DFDC-winner EfficientNet-B7 face classifier to ONNX for detect/.

    pip install torch timm onnx
    curl -L -o models/face/b7.pt https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36
    python scripts/export_dfdc_b7.py models/face/b7.pt models/face/dfdc_b7.onnx

Loads the checkpoint with weights_only=True (tensors and plain containers only, no code).
"""
import re
import sys

import timm
import torch
from torch import nn


class DeepFakeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("tf_efficientnet_b7_ns", pretrained=False)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.0)
        self.fc = nn.Linear(2560, 1)

    def forward(self, x):
        return self.fc(self.dropout(self.avg_pool(self.encoder.forward_features(x)).flatten(1)))


def main(src, dst):
    import numpy as np

    # the checkpoint stores a training metric as a numpy scalar: allow only these data types
    from numpy._core.multiarray import scalar

    safe = [(scalar, "numpy.core.multiarray.scalar"), np.dtype,
            type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(src, map_location="cpu", weights_only=True)
    sd = {re.sub(r"^module\.", "", k): v for k, v in ck.get("state_dict", ck).items()}
    m = DeepFakeClassifier()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print("missing", len(missing), missing[:5], "unexpected", len(unexpected), unexpected[:5])
    if missing:
        sys.exit("weights did not match the model; not exporting")
    m.eval()
    torch.onnx.export(m, torch.zeros(1, 3, 380, 380), dst, input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "N"}, "logit": {0: "N"}}, opset_version=17, dynamo=False)
    print("exported", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
