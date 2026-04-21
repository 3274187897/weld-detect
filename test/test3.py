import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.restoration import denoise_nl_means, denoise_wavelet
from skimage.util import img_as_float, img_as_ubyte

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取图像
img = cv2.imread('7.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("请确保 '1.jpg' 存在！")

# 转为 float [0,1] 用于 skimage 处理
img_float = img_as_float(img)

# 第一步：CLAHE 增强（需 uint8）
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
img_enhanced = clahe.apply(img)  # uint8, [0,255]

# 转为 float 用于后续统一处理
img_enhanced_float = img_as_float(img_enhanced)

# 定义6种滤波方法（输入输出均为 float [0,1]）
def apply_filters(img_float):
    # 1. 高斯滤波
    gauss = cv2.GaussianBlur(img_as_ubyte(img_float), (5, 5), 0)
    gauss = img_as_float(gauss)

    # 2. 均值滤波
    mean = cv2.blur(img_as_ubyte(img_float), (5, 5))
    mean = img_as_float(mean)

    # 3. 中值滤波
    median = cv2.medianBlur(img_as_ubyte(img_float), 5)
    median = img_as_float(median)

    # 4. 双边滤波
    bilateral = cv2.bilateralFilter(img_as_ubyte(img_float), d=9, sigmaColor=75, sigmaSpace=75)
    bilateral = img_as_float(bilateral)

    # 5. 非局部均值 (NLM)
    nlm = denoise_nl_means(
        img_float,
        h=0.08,
        fast_mode=True,
        patch_size=5,
        patch_distance=6,
        channel_axis=None
    )

    # 6. 小波去噪
    wavelet = denoise_wavelet(
        img_float,
        method='BayesShrink',
        mode='soft',
        wavelet='db1',
        channel_axis=None
    )

    return [
        ("高斯滤波", gauss),
        ("均值滤波", mean),
        ("中值滤波", median),
        ("双边滤波", bilateral),
        ("非局部均值", nlm),
        ("小波去噪", wavelet)
    ]

# 应用所有滤波
filtered_results = apply_filters(img_enhanced_float)

# 计算原始 & 增强图的行列均值（使用 uint8 图像计算更直观）
col_mean_orig = np.mean(img, axis=0)
row_mean_orig = np.mean(img, axis=1)
col_mean_enh = np.mean(img_enhanced, axis=0)
row_mean_enh = np.mean(img_enhanced, axis=1)

# 对增强图做自适应二值化（作为基准）
mean_bin_enh = cv2.adaptiveThreshold(img_enhanced, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin_enh = cv2.adaptiveThreshold(img_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

# 创建大图：共 13 行（1行原始模块 + 6个滤波 × 2行）
fig = plt.figure(figsize=(22, 42))  # 宽22，高42

# ========================
# 第1行：CLAHE增强模块
# ========================
ax = plt.subplot2grid((13, 5), (0, 0))
ax.imshow(img_enhanced, cmap='gray')
ax.set_title('CLAHE 增强图像', fontsize=12, fontweight='bold')
ax.axis('off')

ax = plt.subplot2grid((13, 5), (0, 1))
ax.plot(col_mean_orig, color='blue', linewidth=1.5, label='原始图像')
ax.plot(col_mean_enh, color='red', linewidth=1.5, label='增强图像')
ax.set_title('列灰度均值变化\n(原始 vs 增强)', fontsize=11)
ax.set_ylim(0, 255)
ax.grid(True, linestyle='--', alpha=0.3)
ax.legend(fontsize=9)

ax = plt.subplot2grid((13, 5), (0, 2))
ax.plot(row_mean_orig, color='blue', linewidth=1.5, label='原始图像')
ax.plot(row_mean_enh, color='red', linewidth=1.5, label='增强图像')
ax.set_title('行灰度均值变化\n(原始 vs 增强)', fontsize=11)
ax.set_ylim(0, 255)
ax.grid(True, linestyle='--', alpha=0.3)
ax.legend(fontsize=9)

ax = plt.subplot2grid((13, 5), (0, 3))
ax.imshow(mean_bin_enh, cmap='gray')
ax.set_title('均值自适应\n(增强图像)', fontsize=11)
ax.axis('off')

ax = plt.subplot2grid((13, 5), (0, 4))
ax.imshow(gauss_bin_enh, cmap='gray')
ax.set_title('高斯自适应\n(增强图像)', fontsize=11)
ax.axis('off')

# ========================
# 后续：6种滤波，每种占2行（实际用第1行）
# ========================
for i, (name, filtered_img) in enumerate(filtered_results):
    row_start = (i + 1) * 2  # 第1个滤波从第2行开始（索引2）

    # 确保图像在 [0, 1] 范围内
    filtered_img = np.clip(filtered_img, 0, 1)

    # 转回 uint8 用于 OpenCV 二值化和显示
    filtered_uint8 = img_as_ubyte(filtered_img)

    # 计算行列均值
    col_mean_filt = np.mean(filtered_uint8, axis=0)
    row_mean_filt = np.mean(filtered_uint8, axis=1)

    # 自适应二值化
    mean_bin = cv2.adaptiveThreshold(filtered_uint8, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
    gauss_bin = cv2.adaptiveThreshold(filtered_uint8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

    # 第一列：滤波结果图
    ax = plt.subplot2grid((13, 5), (row_start, 0))
    ax.imshow(filtered_uint8, cmap='gray')
    ax.set_title(f'{name}\n(作用于增强图)', fontsize=12, fontweight='bold')
    ax.axis('off')

    # 第二列：列灰度均值对比
    ax = plt.subplot2grid((13, 5), (row_start, 1))
    ax.plot(col_mean_enh, color='red', linewidth=1.5, label='增强图像')
    ax.plot(col_mean_filt, color='green', linewidth=1.5, label=f'{name} 图像')
    ax.set_title(f'列灰度均值变化\n(增强 vs {name})', fontsize=11)
    ax.set_ylim(0, 255)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(fontsize=9)

    # 第三列：行灰度均值对比
    ax = plt.subplot2grid((13, 5), (row_start, 2))
    ax.plot(row_mean_enh, color='red', linewidth=1.5, label='增强图像')
    ax.plot(row_mean_filt, color='green', linewidth=1.5, label=f'{name} 图像')
    ax.set_title(f'行灰度均值变化\n(增强 vs {name})', fontsize=11)
    ax.set_ylim(0, 255)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(fontsize=9)

    # 第四列：均值自适应二值化
    ax = plt.subplot2grid((13, 5), (row_start, 3))
    ax.imshow(mean_bin, cmap='gray')
    ax.set_title(f'均值自适应\n({name})', fontsize=11)
    ax.axis('off')

    # 第五列：高斯自适应二值化
    ax = plt.subplot2grid((13, 5), (row_start, 4))
    ax.imshow(gauss_bin, cmap='gray')
    ax.set_title(f'高斯自适应\n({name})', fontsize=11)
    ax.axis('off')

# 调整布局并显示（不保存）
plt.tight_layout(pad=3.0, h_pad=2.5, w_pad=1.0)
plt.show()