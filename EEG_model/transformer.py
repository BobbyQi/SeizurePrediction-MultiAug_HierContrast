import torch
import torch.nn as nn
from torchinfo import summary
from thop import profile
import time


class EEGTransformer(nn.Module):
    def __init__(self, input_channels=18, seq_length=1024, d_model=128, nhead=8, num_layers=4, dim_feedforward=512,
                 dropout=0.1, num_classes=2):
        super(EEGTransformer, self).__init__()

        self.seq_length = seq_length
        self.input_channels = input_channels
        self.d_model = d_model

        # 将通道映射到 d_model（做 embedding）
        self.input_proj = nn.Linear(input_channels, d_model)

        # Positional encoding
        self.positional_encoding = nn.Parameter(torch.randn(seq_length, d_model))

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # [B, T, C]
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 最终分类器
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, mode='classifier'):
        # x: [B, 1, T, C] → [B, T, C]
        x = x.squeeze(1)

        # x: [B, T, C] → [B, T, d_model]
        x = self.input_proj(x)

        # 加上位置编码: [B, T, d_model] + [T, d_model]
        x = x + self.positional_encoding.unsqueeze(0)

        # Transformer Encoder
        x = self.transformer_encoder(x)  # [B, T, d_model]

        # Pooling (mean over time dimension)
        x = x.mean(dim=1)  # [B, d_model]

        # 分类
        out = self.classifier(x)  # [B, num_classes]
        return out


def calculate_transformer_energy(model, input_size=(64, 1, 1024, 18), device='cpu'):
    """
    计算 Transformer 的能量消耗（假设每 MAC 操作消耗 4.6pJ）。
    :param model: 模型实例
    :param input_size: 输入尺寸
    :param device: 运行设备 ('cpu' 或 'cuda')
    :return: Transformer 能量消耗 (mJ)
    """
    total_macs = 0

    def hook_fn(module, input, output):
        nonlocal total_macs
        if isinstance(module, nn.Linear):
            # 获取输入和输出尺寸
            input_shape = input[0].shape
            output_shape = output.shape

            # 计算 MACs
            macs_per_output = input_shape[-1]  # 线性层的 MACs 是输入特征维度
            total_macs += macs_per_output * torch.prod(torch.tensor(output_shape[:-1])).item()

    # 注册 hook
    hooks = []
    for layer in model.modules():
        if isinstance(layer, nn.Linear):  # Transformer 中主要计算线性层的 MACs
            hooks.append(layer.register_forward_hook(hook_fn))

    # 前向传播以触发 hook
    dummy_input = torch.randn(*input_size).to(device)
    model(dummy_input)

    # 移除 hook
    for hook in hooks:
        hook.remove()

    # 转换为能量消耗 (假设每 MAC 操作消耗 4.6pJ)
    energy_joules = total_macs * 4.6e-12
    energy_millijoules = energy_joules * 1e3
    return energy_millijoules


def measure_inference_time(model, input_size=(64, 1, 1024, 18), device='cpu', num_runs=100):
    """
    测量模型的推理时间。
    :param model: 模型实例
    :param input_size: 输入尺寸
    :param device: 运行设备 ('cpu' 或 'cuda')
    :param num_runs: 运行次数（取平均值）
    :return: 平均推理时间 (ms)
    """
    model.to(device)
    dummy_input = torch.randn(*input_size).to(device)  # 确保形状正确
    model.eval()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    timings = []

    with torch.no_grad():
        for _ in range(num_runs):
            if device == 'cuda':
                start_event.record()
                _ = model(dummy_input)
                end_event.record()
                torch.cuda.synchronize()
                elapsed_time_ms = start_event.elapsed_time(end_event)
            else:
                start_time = time.time()
                _ = model(dummy_input)
                elapsed_time_ms = (time.time() - start_time) * 1000

            timings.append(elapsed_time_ms)

    avg_time_ms = sum(timings) / len(timings)
    return avg_time_ms


if __name__ == "__main__":
    # 初始化模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = EEGTransformer().to(device)  # 将模型移动到 GPU
