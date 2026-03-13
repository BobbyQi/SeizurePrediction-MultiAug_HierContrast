## https://github.com/coreylammie/Memristive-Seizure-Detection-and-Prediction-by-Parallel-Convolutional-Neural-Networks/blob/master/network_training/Network.py

class ParallelConvolution(nn.Module):
    def __init__(self, size=32):
        super(ParallelConvolution, self).__init__()
        # 减少输出通道数
        self.conv1 = qnn.QuantConv2d(1, 16, kernel_size=(size, 3), weight_bit_width=6)
        self.conv2 = qnn.QuantConv2d(1, 16, kernel_size=(62 - size, 3), weight_bit_width=6)

        # 增加额外的卷积层
        self.conv3 = qnn.QuantConv2d(32, 64, kernel_size=(3, 3), weight_bit_width=6)

        self.avgpool = nn.AvgPool2d(kernel_size=(2, 2))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.linear = None  # 初始化为 None
        self.classification = qnn.QuantLinear(8, 2, bias=True, weight_bit_width=4)

    def forward(self, x):
        device = x.device  # 确保所有操作在同一设备

        # 确保输入是 4D 张量 [batch_size, channels, height, width]
        if x.dim() == 3:
            x = x.unsqueeze(1)  # 添加通道维度
        x = x.to(device)

        out1 = F.relu(self.conv1(x))
        out2 = F.relu(self.conv2(x))

        # 对齐形状（如果需要）
        min_height = min(out1.size(2), out2.size(2))
        min_width = min(out1.size(3), out2.size(3))
        out1 = out1[:, :, :min_height, :min_width]
        out2 = out2[:, :, :min_height, :min_width]

        x = torch.cat((out1, out2), dim=1)

        # 增加额外的卷积层
        x = F.relu(self.conv3(x))

        x = self.avgpool(x)
        x = self.flatten(x)

        # 动态初始化 linear，并绑定到输入设备
        if self.linear is None:
            self.linear = qnn.QuantLinear(x.size(1), 8, bias=True, weight_bit_width=4).to(device)

        x = self.dropout(x)
        x = self.linear(x)
        out = self.classification(x)
        return out

def calculate_conv_energy(model, input_shape, E_op=1.0e-9):
    """
    计算卷积能量
    :param model: 模型
    :param input_shape: 输入形状 (channels, height, width)
    :param E_op: 每次浮点运算的能量（焦耳/FLOP）
    :return: 总卷积能量（焦耳）
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 创建输入张量
    input_tensor = torch.randn(1, *input_shape).to(device)

    # 计算每一层的 FLOPs
    flops_dict = {}
    def hook_fn(module, input, output):
        if isinstance(module, nn.Conv2d):
            flops = 2 * output.size(2) * output.size(3) * module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
            flops_dict[module] = flops

    # 注册钩子
    hooks = []
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            hook = layer.register_forward_hook(hook_fn)
            hooks.append(hook)

    # 前向传播以计算 FLOPs
    with torch.no_grad():
        model(input_tensor)

    # 移除钩子
    for hook in hooks:
        hook.remove()

    # 计算总卷积能量
    total_conv_energy = sum(flops * E_op for flops in flops_dict.values())
    return total_conv_energy


def evaluate_model(model, input_shape=(1, 128, 18)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 将输入形状调整为 4D 张量 [batch_size, channels, height, width]
    input_tensor = torch.randn(1, *input_shape).to(device)

    print("=== Model Summary ===")
    summary(model, input_size=input_shape)  # 使用 torchinfo 打印模型结构

    # ✅ 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,}")

    # ✅ 计算 FLOPs
    flops, _ = profile(model, inputs=(input_tensor,))  # 使用 thop 计算 FLOPs
    print(f"Total FLOPs: {flops:,}")

    # ✅ 计算卷积能量
    E_op = 1.0e-9  # FP32 的每次浮点运算能量
    total_conv_energy = calculate_conv_energy(model, input_shape, E_op)
    print(f"Total Convolution Energy: {total_conv_energy:.10f} Joules")

    # ✅ 计算推理时间
    model.eval()
    with torch.no_grad():
        start_time = time.time()
        for _ in range(100):
            _ = model(input_tensor)
        end_time = time.time()

    avg_latency = (end_time - start_time) / 100 * 1000  # 计算平均推理时间 (ms)
    print(f"Average Inference Time: {avg_latency:.3f} ms")


# 评估 ParallelConvolution
model = ParallelConvolution(size=32)
evaluate_model(model, input_shape=(1, 128, 18))