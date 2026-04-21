import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===================== Matplotlib 中文支持 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ===================== 局部统计量（统一计算） =====================
def local_mean_std(img, block_size):
    img = img.astype(np.float32)
    mean = cv2.blur(img, (block_size, block_size))
    var = cv2.blur(img ** 2, (block_size, block_size)) - mean ** 2
    var[var < 0] = 0  # 防止数值误差
    std = np.sqrt(var)
    return mean, std


# ===================== 统一阈值模型接口 =====================
def adaptive_threshold_model(img, mean, std, method, C=2, k=0.2, R=None):
    if R is None:
        R = np.max(std)

    if method == 'mean':
        T = mean - C
    elif method == 'gaussian':
        T = cv2.GaussianBlur(mean, (5, 5), 0) - C
    elif method == 'niblack':
        T = mean + k * std
    elif method == 'sauvola':
        T = mean * (1 + k * (std / R - 1))
    elif method == 'wolf':
        T = mean - k * (R - std)
    else:
        raise ValueError("未知方法")

    return np.where(img > T, 255, 0).astype(np.uint8)


# ===================== 中值邻域阈值（非统计法） =====================
def median_threshold(img, block_size, C):
    median = cv2.medianBlur(img, block_size)
    return np.where(img > (median - C), 255, 0).astype(np.uint8)


# ===================== 读取图像 =====================
img = cv2.imread(r'F:\Desktop\nbtj-weld\test\4.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("图像读取失败，请检查路径")

# ===================== CLAHE 增强 =====================
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
img_enhanced = clahe.apply(img)

# ===================== 高斯滤波 =====================
img_blur = cv2.GaussianBlur(img_enhanced, (5, 5), 0)

# ===================== 行 / 列灰度曲线 =====================
col_mean_orig = np.mean(img, axis=0)
col_mean_enh = np.mean(img_enhanced, axis=0)
col_mean_blur = np.mean(img_blur, axis=0)

row_mean_orig = np.mean(img, axis=1)
row_mean_enh = np.mean(img_enhanced, axis=1)
row_mean_blur = np.mean(img_blur, axis=1)

# ===================== 参数 =====================
block_size = 15
C = 2
k = 0.2

# ===================== 统一统计量 =====================
mean_enh, std_enh = local_mean_std(img_enhanced, block_size)
mean_blur, std_blur = local_mean_std(img_blur, block_size)

methods = ['mean', 'gaussian', 'niblack', 'sauvola', 'wolf']
titles = {
    'mean': '均值',
    'gaussian': '高斯',
    'niblack': 'Niblack',
    'sauvola': 'Sauvola',
    'wolf': 'Wolf-Jolion',
    'median': '中值邻域'
}

# ===================== 二值化结果 =====================
bin_enh = {m: adaptive_threshold_model(img_enhanced, mean_enh, std_enh, m, C, k) for m in methods}
bin_enh['median'] = median_threshold(img_enhanced, block_size, C)

bin_blur = {m: adaptive_threshold_model(img_blur, mean_blur, std_blur, m, C, k) for m in methods}
bin_blur['median'] = median_threshold(img_blur, block_size, C)


from matplotlib.gridspec import GridSpec

# ===================== 可视化（4行布局） =====================
fig = plt.figure(figsize=(26, 16))  # 调高高度以容纳4行

# 4 行 × 9 列
gs = GridSpec(
    4, 9,
    width_ratios=[2.3, 2.0, 0.3, 1, 1, 1, 1, 1, 1],
    height_ratios=[1, 1, 1, 1],  # 四等分高度
    wspace=0.35,
    hspace=0.35
)

# ========== 第0-1行：CLAHE 增强图像（跨第0-1行，第0列） ==========
ax_img_enh = fig.add_subplot(gs[0:2, 0])
ax_img_enh.imshow(img_enhanced, cmap='gray')
ax_img_enh.set_title('CLAHE 增强图像', fontweight='bold')
ax_img_enh.axis('off')

# ========== 第0行：列灰度均值（原图 vs 增强） ==========
ax_col_enh = fig.add_subplot(gs[0, 1])
ax_col_enh.plot(col_mean_orig, label='原图')
ax_col_enh.plot(col_mean_enh, label='增强')
ax_col_enh.set_title('列灰度均值')
ax_col_enh.set_ylim(0, 255)
ax_col_enh.legend(fontsize=8)
ax_col_enh.grid(alpha=0.3)

# ========== 第1行：行灰度均值（原图 vs 增强） ==========
ax_row_enh = fig.add_subplot(gs[1, 1])
ax_row_enh.plot(row_mean_orig, label='原图')
ax_row_enh.plot(row_mean_enh, label='增强')
ax_row_enh.set_title('行灰度均值')
ax_row_enh.set_ylim(0, 255)
ax_row_enh.legend(fontsize=8)
ax_row_enh.grid(alpha=0.3)

# ========== 第2-3行：高斯滤波图像（跨第2-3行，第0列） ==========
ax_img_blur = fig.add_subplot(gs[2:4, 0])
ax_img_blur.imshow(img_blur, cmap='gray')
ax_img_blur.set_title('高斯滤波图像', fontweight='bold')
ax_img_blur.axis('off')

# ========== 第2行：列灰度均值（原图 vs 高斯） ==========
ax_col_blur = fig.add_subplot(gs[2, 1])
ax_col_blur.plot(col_mean_orig, label='原图')
ax_col_blur.plot(col_mean_blur, label='高斯')
ax_col_blur.set_title('列灰度均值')
ax_col_blur.set_ylim(0, 255)
ax_col_blur.legend(fontsize=8)
ax_col_blur.grid(alpha=0.3)

# ========== 第3行：行灰度均值（原图 vs 高斯） ==========
ax_row_blur = fig.add_subplot(gs[3, 1])
ax_row_blur.plot(row_mean_orig, label='原图')
ax_row_blur.plot(row_mean_blur, label='高斯')
ax_row_blur.set_title('行灰度均值')
ax_row_blur.set_ylim(0, 255)
ax_row_blur.legend(fontsize=8)
ax_row_blur.grid(alpha=0.3)

# ========== 方法对比：前两行用 bin_enh，后两行用 bin_blur ==========
method_order = ['mean', 'gaussian', 'median', 'niblack', 'sauvola', 'wolf']

# CLAHE 结果（第0-1行）
for i, key in enumerate(method_order):
    r = i // 3          # 0 或 1
    c = i % 3           # 0,1,2
    ax = fig.add_subplot(gs[r, 3 + c])
    ax.imshow(bin_enh[key], cmap='gray')
    ax.set_title(titles[key], fontsize=9)
    ax.axis('off')

# 高斯结果（第2-3行）
for i, key in enumerate(method_order):
    r = 2 + (i // 3)    # 2 或 3
    c = i % 3           # 0,1,2
    ax = fig.add_subplot(gs[r, 3 + c])
    ax.imshow(bin_blur[key], cmap='gray')
    ax.set_title(titles[key] + " (高斯)", fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.show()