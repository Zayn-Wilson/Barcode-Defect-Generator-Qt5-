# Barcode Defect Generator (Qt5)

一个面向工业视觉场景的 **条形码缺陷生成桌面工具**。  
该工具基于 `PyQt5 + OpenCV + Pillow`，用于从输入图片中自动提取高质量条形码 ROI，筛选中间层样本，并在条形码区域内合成可控缺陷，最终输出可用于检测训练或人工质检的数据。

---

## 功能特性

- 自动识别图片中的条形码 ROI
- 基于平均阈值筛选高质量中间层样本
- 支持多类别缺陷素材选择
- 在条形码 ROI 内随机合成缺陷
- Preview 中支持中文缺陷标签显示，不乱码
- 支持人工删除不合适缺陷，并同步更新标注
- 输出原图、生成图、YOLO 标签、ROI 预览图
- 适合作为后续 GitHub 迭代的基础版本

---

## 仓库结构

```text
barcode-defect-generator-github/
├─ app/
│  └─ barcode_defect_generator_qt5.py
├─ docs/
│  └─ usage.md
├─ assets/
│  ├─ templates/
│  │  └─ txm.png
│  └─ classes/
│     └─ classes.txt
├─ data/
│  ├─ inputs/
│  └─ defect_patches/
├─ outputs/
├─ requirements.txt
└─ README.md
```

---

## 环境要求

推荐环境：

- Windows 10 / Windows 11
- Python 3.9 ~ 3.11

依赖：

```text
PyQt5>=5.15.0
opencv-python>=4.5.0
numpy>=1.19.0
Pillow>=8.0.0
```

安装命令：

```bash
pip install -r requirements.txt
```

---

## 快速开始

### 1. 准备输入图片

将待处理图片放入：

`data/inputs/`

如果存在同名 `.txt`，工具会在输出标签时一并保留原始 YOLO 标注。

### 2. 启动程序

在仓库根目录执行：

```bash
python app/barcode_defect_generator_qt5.py
```

### 3. 操作流程

在界面中依次执行：

1. 选择输入图片目录
2. 选择输出目录
3. 点击 `识别并筛选高匹配条形码ROI`
4. 勾选需要合成的缺陷类别（支持多选）
5. 点击 `生成缺陷预览`
6. 人工删除不合适缺陷
7. 点击 `保存输出到四个目录`

---

## 输出结果

默认输出到 `outputs/`，包含：

```text
outputs/
├─ original/
├─ generated/
├─ labels/
├─ roi_preview/
└─ session_meta.csv
```

说明：

- `original/`：原始图片
- `generated/`：缺陷生成图
- `labels/`：YOLO 标注文件
- `roi_preview/`：带 ROI 框与中文缺陷标签的预览图
- `session_meta.csv`：当前输出会话信息

---

## 中文显示说明

本工具已处理 OpenCV 中文乱码问题。

实现方式：

- 不直接使用 `cv2.putText()` 绘制中文
- 使用 `Pillow.ImageDraw` + Windows 中文字体渲染

因此缺陷标注可稳定显示为：

- `0:条形码杂质`
- `1:罐身划痕`

---

## 文档

详细使用流程请查看：

`docs/usage.md`

---

## 适合继续迭代的方向

- 支持阈值手动调节
- 支持单张图片重新生成缺陷
- 支持缩略图列表
- 支持点击图片直接删除缺陷
- 支持 train/val 数据集自动拆分
- 支持保存会话配置

---

## 许可证建议

当前仓库尚未附带许可证文件。  
如果准备公开到 GitHub，建议根据你的使用方式补充：

- `MIT`
- `Apache-2.0`
- 或公司内部自定义许可证

---

## 作者当前版本说明

本版本为精简整理版，重点保留：

- Qt5 图形界面工具
- 输入输出目录结构
- 条形码模板与类别文件
- 缺陷素材目录
- 使用文档

适合直接作为 GitHub 初始版本上传，并在后续迭代中继续扩展。

