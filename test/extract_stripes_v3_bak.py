import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from matplotlib.gridspec import GridSpec

# ============================================
# 参数配置区
# ============================================

# 图像路径
IMG_PATH = 'bmps/11.bmp'  # 待处理图像的相对路径

# 图像预处理参数
CLAHE_CLIPLIMIT = 2.0  # CLAHE对比度限制，值越大对比度增强越强
CLAHE_TILE_SIZE = (6, 6)  # CLAHE网格大小，用于局部对比度增强
GAUSSIAN_KERNEL = (5, 5)  # 高斯滤波核大小，用于平滑图像降噪

# 列方向边界检测参数
COL_PEAK_DISTANCE = 20  # 白条纹波峰之间的最小距离
COL_PEAK_PROMINENCE = 20  # 白条纹波峰的最小显著度，用于过滤噪声
COL_PEAK_HEIGHT = 100  # 白条纹波峰的最小灰度值

# 行方向稳定性检测参数
STD_THRESHOLD = 10  # 行灰度标准差阈值，小于此值认为灰度稳定
WINDOW_SIZE = 5  # 滑动窗口大小，用于局部稳定性检测
GRAY_RANGE_OFFSET = 10  # 灰度有效范围偏移量，有效区间 = 中位数 ± 此值

# 暗条纹提取参数
DARK_STRIPE_OFFSET = 5  # 暗条纹从中心向左右各偏移的像素数
DARK_VALLEY_DISTANCE = 15  # 暗条纹波谷之间的最小距离
DARK_VALLEY_PROMINENCE = 15  # 暗条纹波谷的最小显著度，用于过滤噪声
DARK_VALLEY_HEIGHT = 20  # 暗条纹波谷的最小显著度高度

# 可视化设置
FIG_SIZE = (18, 12)  # 输出图像的画布尺寸（宽，高），单位英寸

# 设置中文字体和解决负号显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 读取图像和预处理
# ============================================
import os
img_path = os.path.join(os.path.dirname(__file__), IMG_PATH)
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# 图像预处理
clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIPLIMIT, tileGridSize=CLAHE_TILE_SIZE)
img_enhanced = clahe.apply(img)
img_blur = cv2.GaussianBlur(img_enhanced, GAUSSIAN_KERNEL, 0)

# 计算行列灰度均值
col_mean = np.mean(img_blur, axis=0)  # 列均值（水平方向变化）
row_mean = np.mean(img_blur, axis=1)  # 行均值（垂直方向变化）

print("="*60)
print("开始提取暗条纹")
print("="*60)

# ============================================
# 步骤1：找到左白条纹左边界和右白条纹右边界
# ============================================
print("\n步骤1: 确定列方向的边界（左白条纹左边界、右白条纹右边界）")
print("-" * 60)

# 找列灰度均值曲线的波峰（白条纹位置）
peaks, properties = find_peaks(col_mean, 
                                distance=COL_PEAK_DISTANCE,
                                prominence=COL_PEAK_PROMINENCE,
                                height=COL_PEAK_HEIGHT)

# 按位置排序
sorted_peaks = np.sort(peaks)

print(f"检测到 {len(sorted_peaks)} 个白条纹位置: {sorted_peaks}")

if len(sorted_peaks) >= 2:
    # 最左边的白条纹
    left_white_peak = sorted_peaks[0]
    # 最右边的白条纹
    right_white_peak = sorted_peaks[-1]
    
    print(f"最左白条纹位置: {left_white_peak}")
    print(f"最右白条纹位置: {right_white_peak}")
    
    # 左白条纹的左边界：从波峰向左找灰度值下降的转折点
    left_boundary = left_white_peak
    for j in range(left_white_peak, 0, -1):
        if col_mean[j] < col_mean[j-1]:
            left_boundary = j
            break
    
    # 右白条纹的右边界：从波峰向右找灰度值下降的转折点
    right_boundary = right_white_peak
    for j in range(right_white_peak, len(col_mean)-1):
        if col_mean[j] < col_mean[j+1]:
            right_boundary = j
            break
else:
    print("警告: 检测到的白条纹不足2个")
    left_boundary = 0
    right_boundary = len(col_mean) - 1

print(f"左白条纹左边界: {left_boundary}")
print(f"右白条纹右边界: {right_boundary}")
print(f"列方向有效范围: [{left_boundary}, {right_boundary}], 宽度={right_boundary-left_boundary}")

# ============================================
# 步骤2：找到行方向的有效区间（动态阈值 + 稳定性检测）
# ============================================
print("\n步骤2: 确定行方向的有效区间（稳定性检测）")
print("-" * 60)

STD_THRESHOLD = 10        # 标准差阈值
WINDOW_SIZE = 10          # 滑动窗口大小

# 第一步：动态计算灰度值阈值
# 使用滑动窗口找出所有稳定点（只看标准差，不看灰度值）
stable_points_gray = []
for i in range(len(row_mean) - WINDOW_SIZE):
    window = row_mean[i:i+WINDOW_SIZE]
    std_gray = np.std(window)
    
    # 如果窗口内标准差小，认为是稳定点
    if std_gray <= STD_THRESHOLD:
        stable_points_gray.append(np.mean(window))

if len(stable_points_gray) > 0:
    # 使用稳定点的灰度均值的中位数
    median_gray = np.median(stable_points_gray)
    # 有效区间的灰度范围：中位数 ± GRAY_RANGE_OFFSET
    GRAY_MIN = median_gray - GRAY_RANGE_OFFSET
    GRAY_MAX = median_gray + GRAY_RANGE_OFFSET
    GRAY_THRESHOLD = GRAY_MAX  # 用于后续判断的上限
    
    print(f"动态计算灰度阈值:")
    print(f"  找到 {len(stable_points_gray)} 个稳定点")
    print(f"  稳定点灰度中位数: {median_gray:.2f}")
    print(f"  有效区间灰度范围: [{GRAY_MIN:.2f}, {GRAY_MAX:.2f}]")
else:
    # 如果没有找到稳定点，使用默认值
    median_gray = np.median(row_mean)
    GRAY_MIN = median_gray - GRAY_RANGE_OFFSET
    GRAY_MAX = median_gray + GRAY_RANGE_OFFSET
    GRAY_THRESHOLD = GRAY_MAX
    print(f"警告: 未找到稳定点，使用默认灰度范围: [{GRAY_MIN:.2f}, {GRAY_MAX:.2f}]")

# 使用滑动窗口检测稳定区间
stable_segments = []
i = 0
while i < len(row_mean) - WINDOW_SIZE:
    # 提取窗口内的灰度值
    window = row_mean[i:i+WINDOW_SIZE]
    
    # 检查窗口内是否满足条件
    avg_gray = np.mean(window)
    std_gray = np.std(window)
    
    # 如果窗口内灰度在有效范围内 且 标准差<=STD_THRESHOLD，认为是稳定点
    if GRAY_MIN <= avg_gray <= GRAY_MAX and std_gray <= STD_THRESHOLD:
        # 找到了稳定区间的起点
        start = i
        
        # 向后扩展，直到不满足条件
        j = i
        while j < len(row_mean):
            # 使用扩展窗口检测（从start到j+1）
            current_segment = row_mean[start:j+1]
            if len(current_segment) >= WINDOW_SIZE:
                segment_std = np.std(current_segment)
                segment_avg = np.mean(current_segment)
                
                # 如果标准差或平均灰度超出阈值，停止扩展
                if segment_std > STD_THRESHOLD or segment_avg >= GRAY_THRESHOLD:
                    break
            j += 1
        
        end = j  # 稳定区间的终点
        
        # 只保留长度>=WINDOW_SIZE的有效区间
        if end - start >= WINDOW_SIZE:
            stable_segments.append((start, end))
            i = end  # 跳到区间末尾继续搜索
        else:
            i += 1
    else:
        i += 1

print(f"检测到 {len(stable_segments)} 个稳定区间（灰度在[{GRAY_MIN:.1f}, {GRAY_MAX:.1f}]范围内, 标准差≤{STD_THRESHOLD}）:")
for i_seg, (s, e) in enumerate(stable_segments):
    segment_data = row_mean[s:e]
    avg_gray = np.mean(segment_data)
    std_gray = np.std(segment_data)
    print(f"  稳定区间{i_seg+1}: [{s}, {e}], 长度={e-s}, 平均灰度={avg_gray:.2f}, 标准差={std_gray:.2f}")

# 按长度排序，选择最长的稳定区间
if len(stable_segments) > 0:
    stable_segments_sorted = sorted(stable_segments, key=lambda x: x[1]-x[0], reverse=True)
    
    # 第一稳定区间
    row_start_1, row_end_1 = stable_segments_sorted[0]
    print(f"\n第一稳定区间（最长）: [{row_start_1}, {row_end_1}], 长度={row_end_1-row_start_1}")
    
    # 第二稳定区间（如果存在）
    if len(stable_segments) > 1:
        row_start_2, row_end_2 = stable_segments_sorted[1]
        print(f"第二稳定区间: [{row_start_2}, {row_end_2}], 长度={row_end_2-row_start_2}")
        row_start, row_end = row_start_1, row_end_1
        print(f"✓ 使用第一稳定区间")
    else:
        row_start, row_end = row_start_1, row_end_1
        print(f"✓ 只有一个稳定区间，使用第一区间")
else:
    print("警告: 未找到稳定区间，使用默认区间")
    row_start, row_end = 0, img.shape[0]

print(f"最终有效行区间: [{row_start}, {row_end}], 长度={row_end-row_start}")

# ============================================
# 步骤3：画出最大有效矩形
# ============================================
print("\n步骤3: 确定最大有效矩形")
print("-" * 60)

rect_left = left_boundary
rect_right = right_boundary
rect_top = row_start
rect_bottom = row_end
rect_width = rect_right - rect_left
rect_height = rect_bottom - rect_top

print(f"最大有效矩形:")
print(f"  左上角: ({rect_left}, {rect_top})")
print(f"  右下角: ({rect_right}, {rect_bottom})")
print(f"  宽度: {rect_width}, 高度: {rect_height}")

# ============================================
# 步骤4：在矩形内找暗条纹位置
# ============================================
print("\n步骤4: 在最大有效矩形内找暗条纹位置")
print("-" * 60)

# 在矩形区域内计算列灰度均值
col_mean_in_rect = np.mean(img_blur[rect_top:rect_bottom, rect_left:rect_right+1], axis=0)

# 找波谷（暗条纹位置）
inverted_col_mean = -col_mean_in_rect + np.max(col_mean_in_rect)
valleys, valley_properties = find_peaks(inverted_col_mean,
                                         distance=DARK_VALLEY_DISTANCE,
                                         prominence=DARK_VALLEY_PROMINENCE,
                                         height=DARK_VALLEY_HEIGHT)

# 按显著度排序，取前4个
sorted_valley_indices = np.argsort(valley_properties['prominences'])[::-1]
top_valleys = valleys[sorted_valley_indices[:min(4, len(valleys))]]
top_valleys_sorted = np.sort(top_valleys)

# 转换到原图坐标系
dark_stripes = []
for i, valley_pos_in_rect in enumerate(top_valleys_sorted):
    # 在原图中的位置
    valley_pos_in_img = rect_left + valley_pos_in_rect
    
    # 左右边界
    left = max(rect_left, valley_pos_in_img - DARK_STRIPE_OFFSET)
    right = min(rect_right, valley_pos_in_img + DARK_STRIPE_OFFSET)
    
    dark_stripes.append({
        'index': i + 1,
        'center_img': valley_pos_in_img,
        'center_rect': valley_pos_in_rect,
        'left': left,
        'right': right,
        'width': right - left
    })

print(f"检测到 {len(dark_stripes)} 条暗条纹:")
for stripe in dark_stripes:
    print(f"  暗条纹{stripe['index']}: 中心={stripe['center_img']}, 范围=[{stripe['left']}:{stripe['right']}], 宽={stripe['width']}")

# ============================================
# 可视化结果
# ============================================
fig = plt.figure(figsize=FIG_SIZE)
gs = GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.3)

# 第一行
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img, cmap='gray')
ax1.set_title('原始图像', fontsize=12, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(img_blur, cmap='gray')
main_rect = plt.Rectangle((rect_left, rect_top), rect_width, rect_height,
                          fill=False, edgecolor='green', linewidth=3, linestyle='--',
                          label='最大有效矩形')
ax2.add_patch(main_rect)
ax2.set_title('增强+滤波图像\n(标注最大有效矩形)', fontsize=12, fontweight='bold')
ax2.legend(loc='upper right', fontsize=8)
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(col_mean, 'b-', linewidth=1.5, label='列灰度均值')
ax3.axvline(x=left_boundary, color='red', linestyle='--', linewidth=2, label=f'左边界={left_boundary}')
ax3.axvline(x=right_boundary, color='orange', linestyle='--', linewidth=2, label=f'右边界={right_boundary}')
ax3.axvspan(left_boundary, right_boundary, alpha=0.2, color='yellow', label='列有效范围')
ax3.set_title('列灰度均值\n(标注左右边界)', fontsize=10)
ax3.set_xlabel('列索引')
ax3.set_ylabel('平均灰度值')
ax3.grid(True, linestyle='--', alpha=0.3)
ax3.legend(fontsize=8)

ax4 = fig.add_subplot(gs[0, 3])
ax4.plot(row_mean, 'b-', linewidth=1.5, label='行灰度均值')
ax4.axhline(y=GRAY_MAX, color='red', linestyle=':', linewidth=1.5, label=f'上限={GRAY_MAX:.1f}')
ax4.axhline(y=GRAY_MIN, color='orange', linestyle=':', linewidth=1.5, label=f'下限={GRAY_MIN:.1f}')
ax4.axvspan(row_start, row_end, alpha=0.2, color='green', label=f'有效区间[{row_start},{row_end}]')
ax4.set_title('行灰度均值\n(标注有效行区间)', fontsize=10)
ax4.set_xlabel('行索引')
ax4.set_ylabel('平均灰度值')
ax4.grid(True, linestyle='--', alpha=0.3)
ax4.legend(fontsize=8)

# 第二行左侧
ax5 = fig.add_subplot(gs[1, 0])
rect_roi = img_blur[rect_top:rect_bottom, rect_left:rect_right]
ax5.imshow(rect_roi, cmap='gray')
ax5.set_title(f'最大有效矩形区域\n尺寸: {rect_width}x{rect_height}', fontsize=12, fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[1, 1])
ax6.imshow(img_blur, cmap='gray')
ax6.set_title('提取的四条暗条纹区域', fontsize=12, fontweight='bold')
for stripe in dark_stripes:
    rect_stripe = plt.Rectangle((stripe['left'], rect_top), stripe['width'], rect_height,
                                fill=True, alpha=0.3, edgecolor='red', linewidth=2,
                                label=f'暗条纹{stripe["index"]}' if stripe['index'] == 1 else "")
    ax6.add_patch(rect_stripe)
ax6.legend(fontsize=8, loc='upper right')
ax6.axis('off')

# 第二行右侧（跨2列居中）
ax7 = fig.add_subplot(gs[1, 2:4])
ax7.plot(col_mean_in_rect, 'g-', linewidth=1.5, label='矩形内列灰度均值')
for stripe in dark_stripes:
    valley_pos_in_rect = stripe['center_rect']
    ax7.axvline(x=valley_pos_in_rect, color='red', linestyle='--', linewidth=1.5,
                 label=f'暗条纹{stripe["index"]}' if stripe['index'] == 1 else "")
    ax7.plot(valley_pos_in_rect, col_mean_in_rect[valley_pos_in_rect], 'ro', markersize=8)
ax7.set_title('矩形内列灰度均值\n(标注暗条纹位置)', fontsize=10)
ax7.set_xlabel('相对列索引')
ax7.set_ylabel('平均灰度值')
ax7.grid(True, linestyle='--', alpha=0.3)
ax7.legend(fontsize=8)

# 第四行：四条暗条纹分别显示
for i in range(min(4, len(dark_stripes))):
    ax = fig.add_subplot(gs[3, i])
    stripe = dark_stripes[i]
    stripe_roi = img_blur[rect_top:rect_bottom, stripe['left']:stripe['right']]
    ax.imshow(stripe_roi, cmap='gray')
    ax.set_title(f'暗条纹{stripe["index"]}\n[{stripe["left"]}:{stripe["right"]}]', 
                 fontsize=10, fontweight='bold')
    ax.axis('off')

plt.show()

# 输出结果
print(f"\n" + "="*60)
print("处理完成")
print("="*60)
print(f"最大有效矩形: 尺寸 {rect_width}x{rect_height}")
print(f"检测到 {len(dark_stripes)} 条暗条纹")
for stripe in dark_stripes:
    print(f"  暗条纹{stripe['index']}: 中心={stripe['center_img']}, 范围=[{stripe['left']}:{stripe['right']}]")
print("="*60)
