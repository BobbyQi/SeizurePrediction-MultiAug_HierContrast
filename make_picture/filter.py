import numpy as np
import matplotlib.pyplot as plt
import mne
from scipy.signal import spectrogram

未使用滤波器前的频谱图

# 读取 EEG 数据
edf_file = "D:/EEGdataset/chb-mit-scalp-eeg-database-1.0.0/chb02/chb02_16.edf"
raw = mne.io.read_raw_edf(edf_file, preload=True)

# 选择通道
channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
            'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
            'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']

sfreq = raw.info['sfreq']  # 采样率
window_size = 2  # **3 秒窗口**
nperseg = int(window_size * sfreq)

# **截取前 30 秒数据**
raw.crop(tmin=0, tmax=30, verbose=False)

# 计算所有通道的 spectrogram 并求均值
all_Sxx = []
for channel_name in channels:
    if channel_name in raw.ch_names:
        channel_idx = raw.ch_names.index(channel_name)
        eeg_signal = raw.get_data()[channel_idx, :] * 1e6
        eeg_signal -= np.mean(eeg_signal)

        # 计算频谱图
        f, t, Sxx = spectrogram(eeg_signal, fs=sfreq, nperseg=nperseg)
        all_Sxx.append(Sxx)

# 计算平均频谱
mean_Sxx = np.mean(np.array(all_Sxx), axis=0)
mean_Sxx = np.log(mean_Sxx + 1e-6)

# **✅ 归一化**
mean_Sxx = (mean_Sxx - np.min(mean_Sxx)) / (np.max(mean_Sxx) - np.min(mean_Sxx))

# **✅ 画图**
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 24  # 设置全局字体大小
plt.figure(figsize=(8, 6))
plt.pcolormesh(t, f, mean_Sxx, shading='auto', cmap='jet')
plt.colorbar(label="Power (Normalized)")
plt.xlabel("Time (s)", fontsize=24)
plt.ylabel("Frequency (Hz)", fontsize=24)
plt.title("Spectrogram image", fontsize=26)
plt.ylim([0, 130])
plt.show()



#
# # 使用滤波器后的频谱图
# import numpy as np
# import matplotlib.pyplot as plt
# import mne
# from scipy.signal import spectrogram
#
# # 读取 EEG 数据
# edf_file = "D:/EEGdataset/chb-mit-scalp-eeg-database-1.0.0/chb02/chb02_16.edf"  # 请修改为你的文件路径
# raw = mne.io.read_raw_edf(edf_file, preload=True)
#
# # **✅ 高通滤波，去除低频漂移 (1Hz)**
# raw.filter(l_freq=1, h_freq=None, fir_design='firwin')
#
# # **✅ 带阻滤波，去除 50/60Hz 工频噪声**
# raw.notch_filter(freqs=[60, 120], notch_widths=6)  # 针对 57-63Hz 和 117-123Hz
#
# # 选择通道
# channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
#             'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
#             'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']
#
# sfreq = raw.info['sfreq']  # 采样率
# window_size = 2
# nperseg = int(window_size * sfreq)
#
# # **截取前 30 秒数据**
# raw.crop(tmin=0, tmax=30, verbose=False)
#
# # 计算所有通道的 spectrogram 并求均值
# all_Sxx = []
# for channel_name in channels:
#     if channel_name in raw.ch_names:
#         channel_idx = raw.ch_names.index(channel_name)
#         eeg_signal = raw.get_data()[channel_idx, :] * 1e6
#         eeg_signal -= np.mean(eeg_signal)
#
#         # 计算频谱图
#         f, t, Sxx = spectrogram(eeg_signal, fs=sfreq, nperseg=nperseg)
#         all_Sxx.append(Sxx)
#
# # 计算平均频谱
# mean_Sxx = np.mean(np.array(all_Sxx), axis=0)
# mean_Sxx = np.log(mean_Sxx + 1e-6)
#
# # **✅ 归一化**
# mean_Sxx = (mean_Sxx - np.min(mean_Sxx)) / (np.max(mean_Sxx) - np.min(mean_Sxx))
#
# # **✅ 画图**
# plt.rcParams["font.family"] = "Times New Roman"
# plt.rcParams["font.size"] = 24  # 设置全局字体大小
# plt.figure(figsize=(8, 6))
# plt.pcolormesh(t, f, mean_Sxx, shading='auto', cmap='jet')
# plt.colorbar(label="Power (Normalized)")
# plt.xlabel("Time (s)", fontsize=24)
# plt.ylabel("Frequency (Hz)", fontsize=24)
# plt.title("Spectrogram image", fontsize=26)
# plt.ylim([0, 130])
# plt.show()
#
#
