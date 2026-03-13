"""
展示原始 EEG 信号与增强后信号的对比
"""
from __future__ import print_function
import argparse
import os
import pywt
from EEG_dataset.dataset_test import testDataset
from EEG_dataset.dataset_train import trainDataset
from EEG_utils.eeg_utils import GetPatientList, GetSeizureList, GetBatchsize, GetInputChannel

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import torch.utils.data as Data
import random
import matplotlib.pyplot as plt


# 导入自监督对比学习的SVG增强类
class TimesURLAugmentation:
    def __init__(self, device='cuda', mix_rate=0.5, mask_ratio=0.1, crop_scale=(0.5, 1.0)):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.mix_rate = mix_rate
        self.mask_ratio = mask_ratio
        self.crop_scale = crop_scale
        self.wavelet_functions = ['db1', 'sym2', 'coif1']  # 增加不同的小波基函数

    def wavelet_mix(self, x, levels=3, base_mix_rate=0.3):
        """
        Perform wavelet-based frequency mixing with adaptive mix_rate per frequency band.
        """
        B, L, C = x.shape  # 形状为 (B, L, C)，即批次大小、信号长度、通道数
        wavelet_func = random.choice(self.wavelet_functions)

        # 将输入数据从 GPU 转移到 CPU，并转换为 NumPy 数组
        x_cpu = x.cpu().numpy()

        # 对每个样本和每个通道进行小波分解
        coeffs_list = [[pywt.wavedec(x_cpu[i, :, c], wavelet_func, level=levels) for c in range(C)] for i in range(B)]

        # 随机打乱批次索引，用于不同样本间的混合
        shuffle_indices = torch.randperm(B).tolist()
        mixed_coeffs_list = [coeffs_list[idx] for idx in shuffle_indices]

        # 逐批次和逐通道地进行混合
        for i in range(B):
            for c in range(C):
                coeffs = coeffs_list[i][c]
                mixed_coeffs = mixed_coeffs_list[i][c]
                for j in range(len(coeffs)):
                    if isinstance(coeffs[j], np.ndarray):
                        # 根据频带位置调整混合率
                        mix_rate = base_mix_rate * (j + 1) / levels
                        m = np.random.rand(*coeffs[j].shape) < mix_rate
                        coeffs[j][m] = mixed_coeffs[j][m]

        # 小波重构信号
        reconstructed = [[pywt.waverec(coeffs_list[i][c], wavelet_func, mode='symmetric')[:L] for c in range(C)] for i
                         in range(B)]

        reconstructed = np.array(reconstructed)
        # 将重构结果转换为张量并移动到原始设备
        x_aug = torch.tensor(reconstructed, dtype=torch.float32).to(self.device)

        # 确保张量形状为 (B, L, C)
        x_aug = x_aug.view(B, L, C)

        return x_aug


    def time_mask(self, x, mask_scales=[0.05, 0.1]):
        """
        Apply multiple-scale temporal masking to the input, masking different sections with varying lengths.
        """
        B, L, C = x.shape  # 解析形状为 (B, L, C)，即 (batch size, length, channels)
        for scale in mask_scales:
            num_masks = int(L * scale)
            for i in range(B):
                # 确保 num_masks 在合法范围内
                num_masks = min(num_masks, L)

                # 生成掩码索引并确保它们在正确的设备上
                mask_indices = random.sample(range(L), num_masks)
                mask_indices = torch.tensor(mask_indices, dtype=torch.long, device=x.device)

                # # 调试信息
                # print(f"Batch index {i}, Scale {scale}, Mask indices {mask_indices}")
                # print(f"x.shape: {x.shape}, mask_indices.shape: {mask_indices.shape}")

                # 执行掩码操作，将长度维度 (L) 的位置置为 0
                x[i, mask_indices, :] = 0

        return x

    def window_mask(self, x, num_windows_scales=[3, 5, 7], mask_length_range=(10, 20)):
        """
        Apply a mask to random windows of the input sequence at multiple scales.
        Avoid overlapping regions and keep mask lengths small to retain more information.
        """
        B, L, C = x.shape
        for num_windows in num_windows_scales:
            # 确保掩码窗口的数量不会超过序列长度除以最小掩码长度
            num_windows = min(num_windows, L // mask_length_range[0])

            for i in range(B):
                # 追踪已掩码的位置，避免重叠
                masked_positions = set()
                for _ in range(num_windows):
                    # 随机生成掩码长度，确保在指定范围内
                    window_size = random.randint(*mask_length_range)
                    # 确保生成的窗口不会超出序列长度
                    if window_size >= L:
                        continue

                    # 寻找未掩码的起始位置
                    for attempt in range(10):  # 最多尝试10次以找到不重叠的起始位置
                        start = random.randint(0, L - window_size)
                        if all(pos not in masked_positions for pos in range(start, start + window_size)):
                            # 记录掩码位置
                            masked_positions.update(range(start, start + window_size))
                            # 应用掩码
                            x[i, start:start + window_size, :] = 0  # 修正索引
                            print(f"Batch index {i}, Window start: {start}, Window size: {window_size}")  # 调试信息
                            break
        return x

# 可视化函数：显示原始信号和增强后的信号
def visualize_signal(original_signal, augmented_signals):
    fig, axs = plt.subplots(len(augmented_signals) + 1, 1, figsize=(10, 8))
    plt.rcParams["font.family"] = "Times New Roman"  # 设置全局字体为 Times New Roman

    # 提取原始信号的第一个通道，并截取前1024个采样点
    original_signal = original_signal[0, :1024, 0]  # 第一个样本，前1024个采样点，第一个通道
    fs = 256  # 采样率
    time_ticks = np.arange(0, 1025, 256) / fs  # 将采样点转换为时间
    axs[0].set_xticks(np.arange(0, 1025, 256))
    axs[0].set_xticklabels([f'{t:.1f}' for t in time_ticks])  # 设置刻度标签为时间
    # 显示原始信号
    axs[0].plot(original_signal.cpu().numpy(), color='#196B24')#FF8C00
    axs[0].set_title('')  # 清空顶部标题
    # axs[0].set_xlabel('(a) Original EEG Signal', fontsize=13, labelpad=10)  # 增大下方标题字体
    # axs[0].set_xlabel('(a)', fontsize=20, labelpad=10)  # 增大下方标题字体
    axs[0].text(                               #设置左侧标号
        -0.01, 0.5, '(a)',
        transform=axs[0].transAxes,
        ha='right', va='center',
        fontsize=20,
        fontdict={'fontname': 'Times New Roman'}
    )
    axs[0].set_xticks(np.arange(0, 1025, 256))  # 设置x轴刻度：从0到1024，步长为256
    axs[0].tick_params(axis='x', labelsize=18)  # 设置 x 轴刻度字体大小为 12
    axs[0].set_yticks([])  # 移除 y 轴刻度
    axs[0].set_ylabel('')  # 移除 y 轴标签
    # 在 x 轴末尾添加单位
    axs[0].annotate('s', xy=(0.99, -0.145), xycoords='axes fraction', fontsize=22, ha='left', va='center')
    # 显示增强后的信号，并截取前1024个采样点
    # titles = ['(b) Wavelet-Based Frequency Mixing', '(c) Temporal Masking', '(d) Window-Based Masking']
    titles = ['(b)', '(c)', '(d)']
    for i, (aug_signal, title) in enumerate(zip(augmented_signals, titles), start=1):
        fs = 256  # 采样率
        time_ticks = np.arange(0, 1025, 256) / fs  # 将采样点转换为时间
        axs[i].set_xticks(np.arange(0, 1025, 256))
        axs[i].set_xticklabels([f'{t:.1f}' for t in time_ticks])  # 设置刻度标签为时间
        aug_signal = aug_signal[0, :1024, 0]  # 第一个样本，前1024个采样点，第一个通道
        axs[i].plot(aug_signal.cpu().numpy(), color='#1E90FF')
        axs[i].set_title('')  # 清空顶部标题
        # axs[i].set_xlabel(title, fontsize=20, labelpad=10)  # 增大下方标题字体
        axs[i].text(  # 设置左侧标号
            -0.01, 0.5, title,
            transform=axs[i].transAxes,
            ha='right', va='center',
            fontsize=20,
            fontdict={'fontname': 'Times New Roman'}
        )
        axs[i].set_xticks(np.arange(0, 1025, 256))  # 设置x轴刻度：从0到1024，步长为256
        axs[i].tick_params(axis='x', labelsize=18)  # 设置 x 轴刻度字体大小为 12
        axs[i].set_yticks([])  # 移除 y 轴刻度
        axs[i].set_ylabel('')  # 移除 y 轴标签
        # 在 x 轴末尾添加单位
        axs[i].annotate('s', xy=(0.99, -0.145), xycoords='axes fraction', fontsize=22, ha='left', va='center')
    plt.subplots_adjust(hspace=0.6)  # 设置子图间的垂直间距，值越大间距越大

    plt.tight_layout()
    plt.show()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True


def main(train, test, LOO, patient_name, args):
    patient_id = args.patient_id
    cuda = args.cuda
    device_number = args.device_number
    seed = args.seed
    ch_num = args.ch_num
    batch_size = args.batch_size
    model_name = args.model_name
    dataset_name = args.dataset_name
    checkpoint_dir = args.checkpoint_dir

    cuda = cuda and torch.cuda.is_available()
    torch.cuda.set_device(device_number)
    print("set cuda device : ", device_number)
    setup_seed(seed)

    input_channel = GetInputChannel(dataset_name, patient_id, ch_num)
    train_set = trainDataset(dataset_name, train, ite=1, augmentation=args.augmentation, using_ictal=args.using_ictal,
                             scaler=args.balance,
                             patient_id=patient_id, patient_name=patient_name, ch_num=ch_num,
                             target_preictal_interval=args.target_preictal_interval, step_preictal=args.step_preictal)
    test_set = testDataset(dataset_name, test, using_ictal=args.using_ictal, patient_id=patient_id,
                           patient_name=patient_name, ch_num=ch_num,
                           target_preictal_interval=args.target_preictal_interval, step_preictal=args.step_preictal)
    trainloader = Data.DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    testloader = Data.DataLoader(dataset=test_set, batch_size=batch_size, shuffle=True, drop_last=True)

    # 获取一个batch的原始EEG信号
    original_signal_batch, _ = next(iter(trainloader))
    original_signal = original_signal_batch[0]  # 取第一个样本的EEG信号

    # 初始化 SVG 增强对象
    svg = TimesURLAugmentation()

    # 增强后的信号
    augmented_signals = [
        svg.wavelet_mix(original_signal.clone()),
        svg.time_mask(original_signal.clone()),
        svg.window_mask(original_signal.clone()),
        # svg.flipping(original_signal.clone())
    ]

    # 可视化原始信号和增强后的信号
    visualize_signal(original_signal, augmented_signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Seizure predicting on Xuanwu/CHB Dataset')
    parser.add_argument('--device_number', type=int, default=0, metavar='CUDA device number')
    parser.add_argument('--ch_num', type=int, default=18, metavar='number of channel')
    parser.add_argument('--model_name', type=str, default="TA_STS_ConvNet", metavar='used model')
    parser.add_argument('--dataset_name', type=str, default="CHB", metavar='dataset name : XUANWU / CHB')
    parser.add_argument('--target_preictal_interval', type=int, default=30,
                        metavar='how long we decide as preictal. Default set to 15 min')
    parser.add_argument('--step_preictal', type=int, default=1, metavar='step of sliding window (second)')
    parser.add_argument('--loss', type=str, default="CE", metavar='CE:cross entropy   FL:focal loss')
    parser.add_argument('--seed', type=int, default=20221110, metavar='random seed')
    parser.add_argument('--transfer_learning', type=bool, default=False,
                        metavar="whether using transfer learning, loading pre-trained model, train on n-1, test on 1, LOOCV ")
    parser.add_argument('--lock_model', type=bool, default=False, metavar="whether locking the shallow layers")
    parser.add_argument('--domain_adaptation', type=bool, default=False,
                        metavar="whether train using domain adaption (Loss=CE+LocalMMD+GlobalMMD)")
    parser.add_argument('--position_embedding', type=bool, default=False,
                        metavar="whether train use position embedding")
    parser.add_argument('--checkpoint_dir', type=str, default='E:/qilongfei/data/resnet',
                        metavar='model save path')
    parser.add_argument('--log-interval', type=int, default=4, metavar='N')
    parser.add_argument('--to_train', type=bool, default=True)
    parser.add_argument('--TestWhenTraining', type=int, default=0,
                        metavar="whether to test when training on each epoch")
    parser.add_argument('--cuda', type=bool, default=True, metavar="whether to use cuda")
    parser.add_argument("--augmentation", type=int, default=1, metavar='whether to use data augmentation')
    parser.add_argument("--using_ictal", type=int, default=1, metavar='whether to use ictal data')
    parser.add_argument('--balance', type=int, default=1, metavar='whether to balance preictal and interictal data')
    parser.add_argument('--batch_size', type=int, default=256, metavar='batchsize')
    parser.add_argument('--learning_rate', type=float, default=0.001, metavar='learning rate')
    parser.add_argument('--test_every', type=int, default=5, metavar='N')
    parser.add_argument('--learning_rate_decay', type=float, default=0.8, metavar='N')
    parser.add_argument('--weight_decay', type=float, default=5e-4, metavar='N')
    parser.add_argument('--num_epochs', type=int, default=100, metavar='number of epochs')
    parser.add_argument('--early_stop_patience', type=int, default=10, metavar='N')
    args = parser.parse_args()

    # get patient list
    patient_list = GetPatientList(args.dataset_name)
    seizure_list = GetSeizureList(args.dataset_name)

    # Loop over each patient_id in the patient_list
    for patient_id in patient_list:
        patient_name = patient_list[str(patient_id)]
        seizure_count = len(seizure_list[str(patient_id)])
        args.batch_size = GetBatchsize(args.dataset_name, patient_id)
        args.patient_id = patient_id  # <-- Set the patient_id dynamically here
        print("dataset : {} \npatient {} \nseizure count : {}\n".format(args.dataset_name, patient_id, seizure_count))

        # LOOCV for each patient.
        for LOO in seizure_list[str(patient_id)]:
            test = LOO
            train = list(set(seizure_list[str(patient_id)]) - set([test]))
            main(train, test, LOO, patient_name, args)
