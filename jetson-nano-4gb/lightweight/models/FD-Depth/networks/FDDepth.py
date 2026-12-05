import torch
import torch.nn as nn

import os

from .model import model, ModelComponent as mc , modelConfig
from loss.loss import *

from .FDEncoder import FDEncoder, ModelSize
from .FDDecoder import FDDecoder

from utils.utils import *

from datasets.base_dataset import DataType

class FDDepth(model):
    def __init__(self, config:modelConfig, is_measure = False):
        super().__init__(config)

        self.models[mc.ENCODER] = FDEncoder(in_channel=3, model_size=ModelSize.BASE, height=config.height, width=config.width).to(self.device)
        self.models[mc.DECODER] = FDDecoder(self.models[mc.ENCODER].channels,
                                            height = self.config.height,
                                            width = self.config.width,
                                            init_depth = self.config.init_depth
                                            ).to(self.device)
        if is_measure:
            self.measure()

    def save_model(self, path):
        model_path = os.path.join(path, "FDDepth.pth")
        torch.save(self.state_dict(), model_path)
        

    def load_model(self, path):
        model_path = os.path.join(path, "FDDepth.pth")
        self.load_state_dict(torch.load(model_path, map_location=self.device),strict=False)

    def forward(self, kwargs)-> torch.Tensor:
        x = self.standardization(kwargs[DataType.Input])

        d_features = self.models[mc.ENCODER](x)

        d_pred = self.models[mc.DECODER](d_features)

        return d_pred
