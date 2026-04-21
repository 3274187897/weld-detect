import cv2
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和解决负号显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号 '-' 显示为方块的问题

# 读取图像
img = cv2.imread('1.jpg', cv2.IMREAD_GRAYSCALE)

#  第一步：CLAHE 增强 
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
img_enhanced = clahe.apply(img)

#  第二步：高斯滤波（作用于增强图和原图） 
img_blur = cv2.GaussianBlur(img_enhanced, (5, 5), 0)  # 高斯滤波后的增强图
img_blur_orig = cv2.GaussianBlur(img, (5, 5), 0)     # 高斯滤波后的原图

#  第五步：二值化处理 
mean_bin1 = cv2.adaptiveThreshold(img_enhanced, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin1 = cv2.adaptiveThreshold(img_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

mean_bin2 = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin2 = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

# 对原图也进行二值化处理
mean_bin_orig = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin_orig = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

# 对高斯滤波后的原图进行二值化处理
mean_bin_blur_orig = cv2.adaptiveThreshold(img_blur_orig, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2)
gauss_bin_blur_orig = cv2.adaptiveThreshold(img_blur_orig, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2)

#  可视化：4 行 × 3 列
plt.figure(figsize=(20, 16))

#  第1行：原始图像及处理结果 
plt.subplot(4, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('原始图像', fontsize=10, fontweight='bold')
plt.axis('off')

plt.subplot(4, 3, 2)
plt.imshow(mean_bin_orig, cmap='gray')
plt.title('均值自适应\n(原始图像)', fontsize=9)
plt.axis('off')

plt.subplot(4, 3, 3)
plt.imshow(gauss_bin_orig, cmap='gray')
plt.title('高斯自适应\n(原始图像)', fontsize=9)
plt.axis('off')

#  第2行：原始图像的高斯滤波及处理结果 
plt.subplot(4, 3, 4)
plt.imshow(img_blur_orig, cmap='gray')
plt.title('高斯滤波图像\n(原始)', fontsize=10, fontweight='bold')
plt.axis('off')

plt.subplot(4, 3, 5)
plt.imshow(mean_bin_blur_orig, cmap='gray')
plt.title('均值自适应\n(高斯滤波后)', fontsize=9)
plt.axis('off')

plt.subplot(4, 3, 6)
plt.imshow(gauss_bin_blur_orig, cmap='gray')
plt.title('高斯自适应\n(高斯滤波后)', fontsize=9)
plt.axis('off')

#  第3行：CLAHE 增强及处理结果 
plt.subplot(4, 3, 7)
plt.imshow(img_enhanced, cmap='gray')
plt.title('CLAHE 增强图像', fontsize=10, fontweight='bold')
plt.axis('off')

plt.subplot(4, 3, 8)
plt.imshow(mean_bin1, cmap='gray')
plt.title('均值自适应\n(增强图像)', fontsize=9)
plt.axis('off')

plt.subplot(4, 3, 9)
plt.imshow(gauss_bin1, cmap='gray')
plt.title('高斯自适应\n(增强图像)', fontsize=9)
plt.axis('off')

#  第4行：高斯滤波后图像及处理结果 
plt.subplot(4, 3, 10)
plt.imshow(img_blur, cmap='gray')
plt.title('高斯滤波图像\n(增强后)', fontsize=10, fontweight='bold')
plt.axis('off')

plt.subplot(4, 3, 11)
plt.imshow(mean_bin2, cmap='gray')
plt.title('均值自适应\n(滤波图像)', fontsize=9)
plt.axis('off')

plt.subplot(4, 3, 12)
plt.imshow(gauss_bin2, cmap='gray')
plt.title('高斯自适应\n(滤波图像)', fontsize=9)
plt.axis('off')

plt.tight_layout(pad=2.0, h_pad=1.5, w_pad=0.5)
plt.show()