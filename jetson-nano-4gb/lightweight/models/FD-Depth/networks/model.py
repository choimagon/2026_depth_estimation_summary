import torch
import torch.nn as nn
import os

import numpy as np

from dataclasses import dataclass

from abc import ABC, abstractmethod
from enum import Enum

from utils.utils import get_metric_depth, inverse_to_depth

from loss.loss import *
from datasets.base_dataset import DataType

from thop import clever_format
from thop import profile

import time
import statistics

class ModelComponent(str, Enum):
    BACKBONE = "backbone"
    ENCODER  = "encoder"
    DECODER  = "decoder"
    HEAD     = "head"

class Model_Name(str, Enum):
    HF_monodepth = 'HF-monodepth'
    LiteMono = 'LiteMono'
    RepViT = 'RepViT'
    MobileNetV4 = 'MobileNetV4'
    RTSMono = 'RTSMono'
    WaveletMonoDepth = 'WaveletMonoDepth'

@dataclass
class modelConfig:
    model_name:str = ""
    device:str = ""

    height:int = 192
    width:int  = 640

    origin_height:int = 192
    origin_width:int  = 640

    min_depth:float = 0.1
    max_depth:float = 80.0
    init_depth:float = 0.0

    Silog_Weight:float = 10.0
    Smooth_Weight:float = 0.1

class model(nn.Module,ABC):
    def __init__(self, config:modelConfig):
        super().__init__()
        self.config = config
        self.device = config.device
        self.models = nn.ModuleDict()

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1).to(self.device)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1).to(self.device)

        # self.GuideLoss = AttentionRGBGuidedLoss().to(self.device)
    
    @abstractmethod
    def save_model(self, path): raise NotImplementedError
        
    @abstractmethod
    def load_model(self, path): raise NotImplementedError

    def compute_losses(self, kwargs, epoch:int):
        losses = {}
        total_loss = 0.0

        pred           = kwargs[DataType.PRED]
        metric_pred    = kwargs[DataType.Metric_Pred]
        gt             = kwargs[DataType.GT]
        img            = kwargs[DataType.Input]
        # atten          = kwargs[DataType.Atten_map]

        silog_loss = log_scale_invariant_log_loss(pred, gt)
        losses[LossType.SILog] = silog_loss * self.config.Silog_Weight

        smooth_loss = Edge_aware_Smoothness_Loss(pred, img)
        losses[LossType.SMOOTH] = smooth_loss * self.config.Smooth_Weight

        # guided_loss, _ = self.GuideLoss(img, atten)
        # losses[LossType.ATTENTION_GUIDED] = guided_loss * 0.1

        total_loss = losses[LossType.SILog] + losses[LossType.SMOOTH] #+ losses[LossType.ATTENTION_GUIDED]
                                 
        losses[LossType.TOTAL] = total_loss

        return losses

    def standardization(self,x : torch.Tensor)->torch.Tensor:
        return (x - self.mean) / self.std

    def get_metric_depth(self, x : torch.Tensor)->torch.Tensor:
        return get_metric_depth(x, self.config.min_depth, self.config.max_depth)
        #return inverse_to_depth(x, self.config.min_depth, self.config.max_depth)

    # @torch.no_grad()
    # def measure(self):
    #     print("=" * 100)
    #     print(f"{'Component':<12} | {'Params (Total)':>15} | {'Trainable':>15} | {'Memory (MB)':>12} | {'FLOPs (G)':>12}")
    #     print("-" * 100)

    #     # 1. Config에서 높이/너비 가져와서 Dummy Tensor 생성 (1, 3, H, W)
    #     h, w = self.config.height, self.config.width
    #     device = next(self.parameters()).device
    #     dummy_input = torch.randn(1, 3, h, w).to(device)

    #     # 모델을 평가 모드로 전환 (Dropout, BatchNorm 등의 영향 제거)
    #     self.eval()

    #     # 내부 집계용 변수
    #     total_params_sum = 0
    #     total_trainable_sum = 0
    #     total_memory_sum = 0
    #     total_flops_sum = 0

    #     # --- 내부 헬퍼 함수: 개별 모듈 측정 ---
    #     def _measure_module(module, input_tensor, name):
    #         nonlocal total_params_sum, total_trainable_sum, total_memory_sum, total_flops_sum

    #         # 1) Parameter 계산
    #         params_total = sum(p.numel() for p in module.parameters())
    #         params_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    #         params_mem = sum(p.numel() * p.element_size() for p in module.parameters()) / (1024 ** 2)

    #         # 2) FLOPs 계산 (thop 사용)
    #         try:
    #             # thop는 내부적으로 forward를 수행하므로, 입력 텐서 형태가 중요합니다.
    #             # inputs는 튜플 형태로 전달해야 합니다.
    #             flops, _ = profile(module, inputs=(input_tensor, ), verbose=False)
    #             flops_g = flops / 1e9  # GFLOPs 변환
    #         except Exception as e:
    #             print(f"Warning: FLOPs calc failed for {name} - {e}")
    #             flops_g = 0.0

    #         # 3) 출력 및 집계
    #         print(f"{name:<12} | {params_total:>15,} | {params_trainable:>15,} | {params_mem:>12.2f} | {flops_g:>12.3f}")

    #         return flops_g

    #     # =========================================================================
    #     # 1. ENCODER 측정
    #     # =========================================================================
    #     d_features = None # 디코더 입력을 위해 저장할 변수
        
    #     if ModelComponent.ENCODER in self.models:
    #         encoder = self.models[ModelComponent.ENCODER]
            
    #         # Encoder 측정
    #         _measure_module(encoder, dummy_input, "Encoder")
            
    #         # *중요*: Decoder의 FLOPs를 재려면 Encoder가 뱉어내는 실제 feature map이 필요함
    #         # 따라서 Encoder를 실제로 한번 실행해서 출력을 얻음
    #         # 기존 forward 코드: d_features, atten_map, atten_info = encoder(x)
    #         encoder_out = encoder(dummy_input)
            
    #         # Encoder 리턴값이 튜플인지 확인하고 d_features 추출
    #         if isinstance(encoder_out, tuple):
    #             d_features = encoder_out[0] 
    #         else:
    #             d_features = encoder_out

    #     # =========================================================================
    #     # 2. DECODER 측정
    #     # =========================================================================
    #     if ModelComponent.DECODER in self.models and d_features is not None:
    #         decoder = self.models[ModelComponent.DECODER]
            
    #         # Decoder 측정 (Encoder의 출력인 d_features를 입력으로 사용)
    #         _measure_module(decoder, d_features, "Decoder")

    #     # =========================================================================
    #     # 3. 기타 모듈 (Backbone, Head 등 있으면 추가 측정)
    #     # =========================================================================
    #     # 필요시 여기에 추가 로직 작성 (위와 동일한 방식)

    #     print("-" * 100)

    #     # =========================================================================
    #     # 4. TOTAL (전체 모델)
    #     # =========================================================================
    #     # 파라미터는 self.models 전체를 순회하며 정확히 다시 계산 (공유 파라미터 등 고려)
        
    #     # 전체 파라미터 (self.parameters() 사용하면 모든 서브모듈 포함됨)
    #     final_total = sum(p.numel() for p in self.parameters())
    #     final_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
    #     final_mem = sum(p.numel() * p.element_size() for p in self.parameters()) / (1024 ** 2)
        
    #     total_gflops = 0.0
    #     # Encoder GFLOPs
    #     if ModelComponent.ENCODER in self.models:
    #         flops, _ = profile(self.models[ModelComponent.ENCODER], inputs=(dummy_input,), verbose=False)
    #         total_gflops += (flops / 1e9)
            
    #     # Decoder GFLOPs (d_features 재사용)
    #     if ModelComponent.DECODER in self.models and d_features is not None:
    #          flops, _ = profile(self.models[ModelComponent.DECODER], inputs=(d_features,), verbose=False)
    #          total_gflops += (flops / 1e9)

    #     print(f"{'TOTAL':<12} | {final_total:>15,} | {final_trainable:>15,} | {final_mem:>12.2f} | {total_gflops:>12.3f}")
    #     print("=" * 100)
    @torch.no_grad()
    def measure(self):
        print("=" * 120)
        print(
            f"{'Component':<12} | "
            f"{'Params (Total)':>15} | "
            f"{'Trainable':>15} | "
            f"{'Memory (MB)':>12} | "
            f"{'FLOPs (G)':>12} | "
            f"{'Latency (ms)':>13} | "
            f"{'Std (ms)':>9}"
        )
        print("-" * 120)

        h, w = self.config.height, self.config.width
        device = next(self.parameters()).device
        dummy_input = torch.randn(1, 3, h, w).to(device)

        self.eval()

        # =========================================================================
        # 내부 헬퍼 함수: latency 측정
        # =========================================================================
        def _measure_latency(module, input_tensor, warmup=100, iters=1000):
            module.eval()

            times = []

            with torch.inference_mode():
                # warm-up
                for _ in range(warmup):
                    _ = module(input_tensor)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                # measurement
                for _ in range(iters):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    t0 = time.perf_counter()

                    _ = module(input_tensor)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    t1 = time.perf_counter()
                    times.append((t1 - t0) * 1000.0)

            return statistics.mean(times), statistics.pstdev(times)

        # =========================================================================
        # 내부 헬퍼 함수: 개별 모듈 측정
        # =========================================================================
        def _measure_module(module, input_tensor, name):
            # 1) Parameter 계산
            params_total = sum(p.numel() for p in module.parameters())
            params_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            params_mem = sum(p.numel() * p.element_size() for p in module.parameters()) / (1024 ** 2)

            # 2) FLOPs 계산
            try:
                flops, _ = profile(module, inputs=(input_tensor,), verbose=False)
                flops_g = flops / 1e9
            except Exception as e:
                print(f"Warning: FLOPs calc failed for {name} - {e}")
                flops_g = 0.0

            # 3) Latency 계산
            try:
                latency_mean, latency_std = _measure_latency(module, input_tensor)
            except Exception as e:
                print(f"Warning: Latency calc failed for {name} - {e}")
                latency_mean, latency_std = 0.0, 0.0

            # 4) 출력
            print(
                f"{name:<12} | "
                f"{params_total:>15,} | "
                f"{params_trainable:>15,} | "
                f"{params_mem:>12.2f} | "
                f"{flops_g:>12.3f} | "
                f"{latency_mean:>13.3f} | "
                f"{latency_std:>9.3f}"
            )

            return flops_g, latency_mean, latency_std

        # =========================================================================
        # 1. ENCODER 측정
        # =========================================================================
        d_features = None
        total_gflops = 0.0
        total_latency_mean = 0.0
        total_latency_std = 0.0

        if ModelComponent.ENCODER in self.models:
            encoder = self.models[ModelComponent.ENCODER]

            enc_flops, enc_latency, enc_latency_std = _measure_module(
                encoder,
                dummy_input,
                "Encoder"
            )

            total_gflops += enc_flops

            with torch.inference_mode():
                encoder_out = encoder(dummy_input)

            if isinstance(encoder_out, tuple):
                d_features = encoder_out[0]
            else:
                d_features = encoder_out

        # =========================================================================
        # 2. DECODER 측정
        # =========================================================================
        if ModelComponent.DECODER in self.models and d_features is not None:
            decoder = self.models[ModelComponent.DECODER]

            dec_flops, dec_latency, dec_latency_std = _measure_module(
                decoder,
                d_features,
                "Decoder"
            )

            total_gflops += dec_flops

        # =========================================================================
        # 3. TOTAL 측정
        # =========================================================================
        print("-" * 120)

        final_total = sum(p.numel() for p in self.parameters())
        final_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        final_mem = sum(p.numel() * p.element_size() for p in self.parameters()) / (1024 ** 2)

        # 전체 모델 latency 측정
        # 주의: self.forward가 kwargs dict를 받는 구조이므로 dummy_total_input을 구성
        dummy_total_input = {
            DataType.Input: dummy_input
        }

        try:
            total_latency_mean, total_latency_std = _measure_latency(
                self,
                dummy_total_input
            )
        except Exception as e:
            print(f"Warning: TOTAL latency calc failed - {e}")
            total_latency_mean, total_latency_std = 0.0, 0.0

        print(
            f"{'TOTAL':<12} | "
            f"{final_total:>15,} | "
            f"{final_trainable:>15,} | "
            f"{final_mem:>12.2f} | "
            f"{total_gflops:>12.3f} | "
            f"{total_latency_mean:>13.3f} | "
            f"{total_latency_std:>9.3f}"
        )

        print("=" * 120)
    


