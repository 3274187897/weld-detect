import cv2
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和解决负号显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号 '-' 显示为方块的问题

# 读取图像
img = cv2.imread('.\\bmps\\00611__RULER__02__0.874.jpg', cv2.IMREAD_GRAYSCALE)

# 第一步：CLAHE 增强
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
img_enhanced = clahe.apply(img)





# 第二步：高斯滤波（作用于增强图）
img_blur = cv2.GaussianBlur(img_enhanced, (5, 5), 0)

# 第三步：计算列平均灰度曲线
# 第一行曲线：原始图 vs 增强图
col_mean_orig = np.mean(img, axis=0)          # 原图每列平均
col_mean_enh = np.mean(img_enhanced, axis=0)  # 增强图每列平均
col_mean_blur = np.mean(img_blur, axis=0)     # 滤波图每列平均

# 第四步：计算行平均灰度曲线
row_mean_orig = np.mean(img, axis=1)          # 原图每行平均
row_mean_enh = np.mean(img_enhanced, axis=1)  # 增强图每行平均
row_mean_blur = np.mean(img_blur, axis=1)     # 滤波图每行平均

# 第五步：二值化处理
# 第一行：基于增强图
mean_bin1 = cv2.adaptiveThreshold(img_enhanced, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin1 = cv2.adaptiveThreshold(img_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

# 第二行：基于高斯滤波图
mean_bin2 = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin2 = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

# 可视化：2 行 × 5 列（垂直灰度变化曲线）
plt.figure(figsize=(20, 8))

# 第1行
# 1.1 CLAHE 增强图
plt.subplot(2, 5, 1)
plt.imshow(img_enhanced, cmap='gray')
plt.title('CLAHE 增强图像', fontsize=10, fontweight='bold')
plt.axis('off')

# 1.2 灰度变化曲线（原图 vs 增强图）
plt.subplot(2, 5, 2)
plt.plot(col_mean_orig, color='blue', linewidth=1.5, label='原始图像')
plt.plot(col_mean_enh, color='red', linewidth=1.5, label='增强图像')
plt.title('列灰度均值变化\n(原始 vs 增强)', fontsize=9)
plt.xlabel('列索引')
plt.ylabel('平均灰度值')
plt.ylim(0, 255)
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend(fontsize=8)

# 1.3 新增：行灰度均值变化（原始 vs 增强）
plt.subplot(2, 5, 3)
plt.plot(row_mean_orig, color='blue', linewidth=1.5, label='原始图像')
plt.plot(row_mean_enh, color='red', linewidth=1.5, label='增强图像')
plt.title('行灰度均值变化\n(原始 vs 增强)', fontsize=9)
plt.xlabel('行索引')
plt.ylabel('平均灰度值')
plt.ylim(0, 255)
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend(fontsize=8)

# 1.4 均值自适应（增强图）
plt.subplot(2, 5, 4)
plt.imshow(mean_bin1, cmap='gray')
plt.title('均值自适应\n(增强图像)', fontsize=9)
plt.axis('off')

# 1.5 高斯自适应（增强图）
plt.subplot(2, 5, 5)
plt.imshow(gauss_bin1, cmap='gray')
plt.title('高斯自适应\n(增强图像)', fontsize=9)
plt.axis('off')

# 第2行
# 2.1 高斯滤波后图像
plt.subplot(2, 5, 6)
plt.imshow(img_blur, cmap='gray')
plt.title('高斯滤波图像\n(增强后)', fontsize=10, fontweight='bold')
plt.axis('off')

# 2.2 灰度变化曲线（增强图 vs 滤波图）
plt.subplot(2, 5, 7)
plt.plot(col_mean_enh, color='red', linewidth=1.5, label='增强图像')
plt.plot(col_mean_blur, color='green', linewidth=1.5, label='滤波图像')
plt.title('列灰度均值变化\n(增强 vs 滤波)', fontsize=9)
plt.xlabel('列索引')
plt.ylabel('平均灰度值')
plt.ylim(0, 255)
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend(fontsize=8)

# 2.3 新增：行灰度均值变化（增强 vs 滤波）
plt.subplot(2, 5, 8)
plt.plot(row_mean_enh, color='red', linewidth=1.5, label='增强图像')
plt.plot(row_mean_blur, color='green', linewidth=1.5, label='滤波图像')
plt.title('行灰度均值变化\n(增强 vs 滤波)', fontsize=9)
plt.xlabel('行索引')
plt.ylabel('平均灰度值')
plt.ylim(0, 255)
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend(fontsize=8)

# 2.4 均值自适应（滤波图）
plt.subplot(2, 5, 9)
plt.imshow(mean_bin2, cmap='gray')
plt.title('均值自适应\n(滤波图像)', fontsize=9)
plt.axis('off')

# 2.5 高斯自适应（滤波图）
plt.subplot(2, 5, 10)
plt.imshow(gauss_bin2, cmap='gray')
plt.title('高斯自适应\n(滤波图像)', fontsize=9)
plt.axis('off')

plt.tight_layout(pad=2.0, h_pad=1.5, w_pad=0.5)
plt.show()