import cv2
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和解决负号显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取图像
img = cv2.imread('.\\bmps\\32.bmp', cv2.IMREAD_GRAYSCALE)

# 图像预处理
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
img_enhanced = clahe.apply(img)
img_blur = cv2.GaussianBlur(img_enhanced, (5, 5), 0)

# 计算行列灰度均值
col_mean = np.mean(img_blur, axis=0)  # 列均值（水平方向变化）
row_mean = np.mean(img_blur, axis=1)  # 行均值（垂直方向变化）

# ============================================
# 步骤1：从列灰度值找到暗条纹位置（纵坐标）
# ============================================
# 暗条纹在列均值曲线上表现为波谷（最小值）
# 使用峰值检测找波谷（找负峰值）
from scipy.signal import find_peaks

# 找波谷（将曲线反转后找波峰）
inverted_col_mean = -col_mean + np.max(col_mean)
valleys, properties = find_peaks(inverted_col_mean, 
                                  distance=30,      # 最小间距
                                  prominence=20,    # 最小显著度
                                  height=30)        # 最小高度

# 按显著度排序，取前5个最明显的波谷
sorted_indices = np.argsort(properties['prominences'])[::-1]
top_5_valleys = valleys[sorted_indices[:5]]
top_5_valleys_sorted = np.sort(top_5_valleys)

print("检测到的暗条纹位置（列索引）：")
for i, valley in enumerate(top_5_valleys_sorted):
    print(f"  暗条纹{i+1}: 列位置 {valley}, 灰度值 {col_mean[valley]:.2f}")

# ============================================
# 步骤2：从行灰度值找到有效行区间
# ============================================
# 有效区域的特点是灰度值变化明显
# 使用阈值法：找到灰度值高于某个阈值的区域

# 方法1：基于阈值
threshold = np.mean(row_mean) * 0.8  # 阈值为平均值的80%
valid_rows = np.where(row_mean > threshold)[0]

if len(valid_rows) > 0:
    row_start = valid_rows[0]
    row_end = valid_rows[-1]
else:
    # 备用方法：使用梯度变化
    row_gradient = np.abs(np.diff(row_mean))
    valid_rows = np.where(row_gradient > np.mean(row_gradient))[0]
    row_start = valid_rows[0] if len(valid_rows) > 0 else 0
    row_end = valid_rows[-1] if len(valid_rows) > 0 else img.shape[0]

print(f"\n有效行区间：[{row_start}, {row_end}]")
print(f"有效行高度：{row_end - row_start}")

# ============================================
# 步骤3：确定暗条纹的左右边界（谷底向左右各偏移15像素）
# ============================================
# 对于每个暗条纹，以谷底为中心，向左右各偏移15个像素
OFFSET = 15  # 偏移像素数

dark_stripes = []
for i, valley_pos in enumerate(top_5_valleys_sorted):
    # 计算左右边界
    left = max(0, valley_pos - OFFSET)
    right = min(img.shape[1], valley_pos + OFFSET)
    
    dark_stripes.append({
        'center': valley_pos,
        'left': left,
        'right': right,
        'width': right - left
    })

print(f"\n暗条纹详细信息（谷底±{OFFSET}像素）：")
for i, stripe in enumerate(dark_stripes):
    print(f"  暗条纹{i+1}: 中心={stripe['center']}, 左={stripe['left']}, 右={stripe['right']}, 宽={stripe['width']}")

# ============================================
# 步骤4：找出包含所有暗条纹的最大有效矩形
# ============================================
# 矩形的左右边界是所有暗条纹的最小左边界和最大右边界
# 矩形的上下边界是有效行区间

if len(dark_stripes) >= 4:
    # 取前4条暗条纹
    selected_stripes = dark_stripes[:4]
    rect_left = min([s['left'] for s in selected_stripes])
    rect_right = max([s['right'] for s in selected_stripes])
else:
    # 如果少于4条，使用所有检测到的
    rect_left = min([s['left'] for s in dark_stripes])
    rect_right = max([s['right'] for s in dark_stripes])

rect_top = row_start
rect_bottom = row_end
rect_width = rect_right - rect_left
rect_height = rect_bottom - rect_top

print(f"\n最大有效矩形：")
print(f"  左上角：({rect_left}, {rect_top})")
print(f"  右下角：({rect_right}, {rect_bottom})")
print(f"  宽度：{rect_width}, 高度：{rect_height}")

# ============================================
# 步骤5：提取四条暗条纹区域
# ============================================
print(f"\n提取四条暗条纹区域：")
for i, stripe in enumerate(selected_stripes[:4]):
    stripe_roi = img_blur[row_start:row_end, stripe['left']:stripe['right']]
    print(f"  暗条纹{i+1}: 位置[{stripe['left']}:{stripe['right']}, {row_start}:{row_end}], "
          f"尺寸={stripe['right']-stripe['left']}x{row_end-row_start}")

# ============================================
# 可视化结果
# ============================================
fig = plt.figure(figsize=(16, 12))

# 1. 原始图像 + 标注矩形
ax1 = plt.subplot(3, 3, 1)
ax1.imshow(img, cmap='gray')
ax1.set_title('原始图像', fontsize=12, fontweight='bold')
ax1.axis('off')

# 2. 增强+滤波图像 + 标注
ax2 = plt.subplot(3, 3, 2)
ax2.imshow(img_blur, cmap='gray')
# 绘制暗条纹位置
for i, stripe in enumerate(selected_stripes[:4]):
    rect = plt.Rectangle((stripe['left'], 0), stripe['width'], img.shape[0],
                         fill=True, alpha=0.3, edgecolor='red', linewidth=2,
                         label=f'暗条纹{i+1}' if i==0 else "")
    ax2.add_patch(rect)
# 绘制最大矩形
main_rect = plt.Rectangle((rect_left, rect_top), rect_width, rect_height,
                          fill=False, edgecolor='green', linewidth=3, linestyle='--',
                          label='最大有效矩形')
ax2.add_patch(main_rect)
ax2.set_title('增强+滤波图像\n(标注暗条纹和矩形)', fontsize=12, fontweight='bold')
ax2.legend(loc='upper right', fontsize=8)
ax2.axis('off')

# 3. 列灰度均值曲线
ax3 = plt.subplot(3, 3, 3)
ax3.plot(col_mean, 'b-', linewidth=1.5, label='列灰度均值')
for i, valley in enumerate(top_5_valleys_sorted):
    color = 'red' if i < 4 else 'orange'
    ax3.axvline(x=valley, color=color, linestyle='--', linewidth=1.5,
                label=f'暗条纹{i+1}' if i==0 else "")
    ax3.plot(valley, col_mean[valley], 'ro', markersize=8)
ax3.set_title('列灰度均值变化\n(标注暗条纹位置)', fontsize=10)
ax3.set_xlabel('列索引')
ax3.set_ylabel('平均灰度值')
ax3.grid(True, linestyle='--', alpha=0.3)
ax3.legend(fontsize=8)

# 4. 行灰度均值曲线
ax4 = plt.subplot(3, 3, 4)
ax4.plot(row_mean, 'b-', linewidth=1.5, label='行灰度均值')
ax4.axvspan(row_start, row_end, alpha=0.2, color='green', label=f'有效区间')
ax4.axhline(y=threshold, color='r', linestyle=':', linewidth=1, label=f'阈值={threshold:.1f}')
ax4.set_title('行灰度均值变化\n(标注有效行区间)', fontsize=10)
ax4.set_xlabel('行索引')
ax4.set_ylabel('平均灰度值')
ax4.grid(True, linestyle='--', alpha=0.3)
ax4.legend(fontsize=8)

# 5. 最大有效矩形区域（裁剪图）
ax5 = plt.subplot(3, 3, 5)
rect_roi = img_blur[rect_top:rect_bottom, rect_left:rect_right]
ax5.imshow(rect_roi, cmap='gray')
ax5.set_title(f'最大有效矩形区域\n{rect_width}x{rect_height}', fontsize=12, fontweight='bold')
ax5.axis('off')

# 6. 提取的四条暗条纹区域（综合图）
ax6 = plt.subplot(3, 3, 6)
ax6.imshow(img_blur, cmap='gray')
ax6.set_title('提取的四条暗条纹区域', fontsize=12, fontweight='bold')
for i, stripe in enumerate(selected_stripes[:4]):
    rect_stripe = plt.Rectangle((stripe['left'], row_start), stripe['width'], rect_height,
                                fill=True, alpha=0.3, edgecolor='red', linewidth=2, 
                                label=f'暗条纹{i+1}' if i < 4 else "")
    ax6.add_patch(rect_stripe)
ax6.legend(fontsize=8, loc='upper right')
ax6.axis('off')

plt.tight_layout()
plt.show()

# 保存结果
# 保存最大有效矩形区域
cv2.imwrite('max_valid_rect.png', rect_roi)

# 保存四条暗条纹
for i, stripe in enumerate(selected_stripes[:4]):
    stripe_roi = img_blur[row_start:row_end, stripe['left']:stripe['right']]
    cv2.imwrite(f'dark_stripe_{i+1}.png', stripe_roi)

print(f"\n结果已保存到：")
print(f"  - max_valid_rect.png (最大有效矩形)")
print(f"  - dark_stripe_1.png ~ dark_stripe_4.png (四条暗条纹)")
