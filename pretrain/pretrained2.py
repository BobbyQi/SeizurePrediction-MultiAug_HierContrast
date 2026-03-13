import os
from EEG_model.EEGNet2 import EEGNet2
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch.utils.data
import argparse
import numpy as np
import torch.utils.data as Data
from EEG_dataset.dataset_train import trainDataset
from EEG_dataset.dataset_test import testDataset
from EEG_model.ResNet_model import ResNet
from EEG_trainer.trainer import Trainer
from EEG_utils.eeg_utils import GetPatientList, GetSeizureList, GetInputChannel, GetBatchsize, mkdir
import torch
import random
import os
import pywt

import torch.nn as nn
import torch
import torch.nn.functional as F

    # 定义TimesURL风格的数据增强类，使用小波变换、时间掩码、随机裁剪和随机选择增强方式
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


    def time_mask(self, x, mask_scales=[0.05, 0.1, 0.15, 0.2]):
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



    def random_crop(self, x):

        return x

    def window_mask(self, x, num_windows_scales=[3, 5, 7, 10], mask_length_range=(10, 30)):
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
                            x[i, :, start:start + window_size] = 0
                            break
        return x

    def transform(self, x):
        """
        Apply a combination of wavelet mixing, time masking, random cropping, and window masking.
        Ensures a balanced augmentation without over-enhancement.
        """
        augmentation_methods = [self.wavelet_mix, self.time_mask, self.random_crop, self.window_mask]

        # 增强方法的组合策略，至少选择 1 个方法，最多选择 2 个方法
        num_augmentations = random.randint(1, min(2, len(augmentation_methods)))
        chosen_methods = random.sample(augmentation_methods, num_augmentations)

        # 有序或随机执行所选方法
        for method in chosen_methods:
            x = method(x)

        return x

    def strong_transform(self, x):
        augmentation_methods = [self.wavelet_mix, self.time_mask, self.random_crop, self.window_mask]

        # 增强方法的组合策略，至少选择 2 个方法，最多选择 3 个方法
        num_augmentations = random.randint(2, min(3, len(augmentation_methods)))
        chosen_methods = random.sample(augmentation_methods, num_augmentations)

        # 有序或随机执行所选方法
        for method in chosen_methods:
            x = method(x)
        return x

# 多尺度对比学习损失函数
def hierarchical_contrastive_loss(z1, z2, z_neg, alpha=0.8, temporal_unit=0, temperature=0.1):
    """
    Hierarchical contrastive loss including negative samples at multiple scales.
    """
    loss = torch.tensor(0., device=z1.device)
    d = 0

    while z1.size(1) > 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2, z_neg, temperature)
        if d >= temporal_unit:
            if 1 - alpha != 0:
                loss += (1 - alpha) * temporal_contrastive_loss(z1, z2, z_neg, temperature)
        d += 1

        # Downsample to progressively extract multi-scale features
        z1 = F.max_pool1d(z1, kernel_size=2)
        z2 = F.max_pool1d(z2, kernel_size=2)
        z_neg = F.max_pool1d(z_neg, kernel_size=2)

    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2, z_neg, temperature)
            d += 1

    return loss / d




# 实例级对比损失
def instance_contrastive_loss(z1, z2, z_neg, temperature=0.1):
    """
    Instance-level contrastive loss including negative samples for contrastive learning.
    """
    z1_norm = F.normalize(z1, p=2, dim=-1)
    z2_norm = F.normalize(z2, p=2, dim=-1)
    z_neg_norm = F.normalize(z_neg, p=2, dim=-1)

    # Calculate positive sample logits
    pos_logits = torch.sum(z1_norm * z2_norm, dim=-1) / temperature

    # Calculate negative sample logits
    neg_logits = torch.sum(z1_norm.unsqueeze(1) * z_neg_norm.unsqueeze(0), dim=-1) / temperature

    # Combine positive and negative logits
    logits = torch.cat([pos_logits.unsqueeze(-1), neg_logits], dim=-1)

    # Labels: 0 for positive pairs, 1 for negative pairs
    labels = torch.zeros(z1.size(0), dtype=torch.long, device=z1.device)

    return F.cross_entropy(logits, labels)


# 时间级对比损失
def temporal_contrastive_loss(z1, z2, z_neg, temperature=0.1):
    """
    Temporal contrastive loss including negative samples.
    """
    B, T = z1.size()
    if T == 1:
        return z1.new_tensor(0.)

    # Flatten temporal dimensions
    z1 = z1.view(B * T, -1)
    z2 = z2.view(B * T, -1)
    z_neg = z_neg.view(B * T, -1)

    # Normalize feature vectors
    z1_norm = F.normalize(z1, p=2, dim=-1)
    z2_norm = F.normalize(z2, p=2, dim=-1)
    z_neg_norm = F.normalize(z_neg, p=2, dim=-1)

    # Calculate positive sample logits
    pos_logits = torch.sum(z1_norm * z2_norm, dim=-1) / temperature

    # Calculate negative sample logits
    neg_logits = torch.matmul(z1_norm, z_neg_norm.T) / temperature

    # Combine positive and negative logits
    logits = torch.cat([pos_logits.unsqueeze(-1), neg_logits], dim=-1)

    # Labels: 0 for positive pairs, 1 for negative pairs
    labels = torch.zeros(z1.size(0), dtype=torch.long, device=z1.device)

    return F.cross_entropy(logits, labels)




def generate_self_supervised_pairs(data,state_labels, augmentation, time_gap=30):
    """
    Generate positive pairs with mild augmentations and negative pairs using both time gaps and stronger augmentations.
    """
    positive_pairs = []
    negative_pairs = []
    num_samples = data.shape[0]

    for i in range(num_samples):
        # Step 1: Generate a positive pair with mild augmentation
        aug1 = augmentation.transform(data[i])
        aug2 = augmentation.transform(data[i])
        positive_pairs.append((aug1, aug2))

        # Step 2: Select a negative sample from a distant time segment
        # and apply stronger augmentation
        negative_index = (i + time_gap + random.randint(0, 5)) % num_samples
        aug_negative = augmentation.strong_transform(data[negative_index])
        negative_pairs.append((aug1, aug_negative))

    return positive_pairs, negative_pairs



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
    train_set = trainDataset(dataset_name, train, ite=1, augmentation=args.augmentation, using_ictal=args.using_ictal, scaler=args.balance,
                             patient_id=patient_id, patient_name=patient_name, ch_num=ch_num, target_preictal_interval=args.target_preictal_interval, step_preictal=args.step_preictal)
    test_set = testDataset(dataset_name, test, using_ictal=args.using_ictal, patient_id=patient_id, patient_name=patient_name, ch_num=ch_num,
                           target_preictal_interval=args.target_preictal_interval, step_preictal=args.step_preictal)
    trainloader = Data.DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
    testloader = Data.DataLoader(dataset=test_set, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)

    def train(model, device, train_loader, optimizer, augmentation):
        """
        Train function that includes both positive and negative pairs for contrastive learning.
        """
        model.train()
        total_loss = 0
        for data, state_labels in train_loader:
            data = data.to(device)
            state_labels = state_labels.to(device)

            # Generate positive and negative pairs
            positive_pairs, negative_pairs = generate_self_supervised_pairs(data, state_labels, augmentation)

            # For positive pairs
            data_aug1 = [pair[0] for pair in positive_pairs]
            data_aug2 = [pair[1] for pair in positive_pairs]

            # For negative pairs
            neg_samples = [pair[1] for pair in negative_pairs]

            # Find the minimum batch size and sequence length
            min_batch_size = min([x.size(0) for x in data_aug1 + data_aug2 + neg_samples])
            min_len = min([x.size(-1) for x in data_aug1 + data_aug2 + neg_samples])

            # Truncate all tensors to the minimum batch size and length
            data_aug1 = [x[:min_batch_size, :, :min_len] for x in data_aug1]
            data_aug2 = [x[:min_batch_size, :, :min_len] for x in data_aug2]
            neg_samples = [x[:min_batch_size, :, :min_len] for x in neg_samples]

            # Stack the positive pairs
            data_aug1 = torch.stack(data_aug1)
            data_aug2 = torch.stack(data_aug2)

            # Stack the negative pairs
            neg_samples = torch.stack(neg_samples)
            # data_aug1 = [x.to(device) for x in data_aug1]
            # data_aug2 = [x.to(device) for x in data_aug2]
            # neg_samples = [x.to(device) for x in neg_samples]

            # Forward pass
            z1 = model(data_aug1)
            z2 = model(data_aug2)
            z_neg = model(neg_samples)

            # Ensure z1, z2, and z_neg are 2D tensors
            z1 = z1.squeeze(1)
            z2 = z2.squeeze(1)
            z_neg = z_neg.squeeze(1)

            # Calculate hierarchical contrastive loss with negative samples
            loss = hierarchical_contrastive_loss(z1, z2, z_neg, alpha=0.6, temporal_unit=2, temperature=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    device = "cuda"
    model = EEGNet2()
    # model = ParallelConvolution()
    model = nn.DataParallel(model)
    model = model.to(device)
    # resnet的学习率为0.03
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    augmentation = TimesURLAugmentation()
    epochs = 30
    for epoch in range(epochs):
        train_losses = train(model, device, trainloader, optimizer, augmentation)
        print(f"Epoch {epoch}, Training Loss: {np.mean(train_losses)}")

    mkdir("{}/model/{}/{}/{}/pretrain".format(checkpoint_dir, dataset_name, model_name, patient_id))
    torch.save(model.state_dict(),"{}/model/{}/{}/{}/pretrain/patient{}_{}.pth".format(checkpoint_dir, dataset_name, model_name,patient_id, patient_id, LOO))


if __name__ == "__main__":
    # Parse the JSON arguments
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
    parser.add_argument('--checkpoint_dir', type=str, default='E:/qilongfei/data/second',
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