# 条形码缺陷生成工具使用流程

## 1. 工具概述

本工具为基于 `PyQt5` 的桌面界面程序，用于完成以下流程：

1. 输入待识别图片目录
2. 自动识别图片中的条形码 ROI
3. 根据平均阈值筛选出高质量条形码中间层
4. 选择需要合成的缺陷类型（支持多选）
5. 自动生成缺陷 Preview
6. 支持人工快速筛选并删除不合适缺陷
7. 输出原图、缺陷生成图、标注文件、ROI 预览图

对应主程序：

`app/barcode_defect_generator_qt5.py`

---

## 2. 当前环境要求

### 2.1 推荐系统

- Windows 10 / Windows 11
- 已安装中文字体（系统默认一般自带）
  - 微软雅黑 `msyh.ttc`
  - 宋体 `simsun.ttc`
  - 黑体 `simhei.ttf`

### 2.2 Python 版本建议

推荐：

- Python 3.9 ~ 3.11

### 2.3 依赖包

当前仓库依赖如下：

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

## 3. 仓库目录结构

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
└─ requirements.txt
```

### 目录说明

#### `app/`

- 主程序代码目录

#### `docs/`

- 工具使用文档

#### `assets/templates/`

- 条形码模板图

#### `assets/classes/`

- 缺陷类别文件

#### `data/inputs/`

- 默认输入图片目录
- 可放待识别图片与同名 `.txt` 标注

#### `data/defect_patches/`

- 缺陷素材目录
- 已按类别组织

#### `outputs/`

- 默认输出目录

---

## 4. 启动方式

在仓库根目录执行：

```bash
python app/barcode_defect_generator_qt5.py
```

Windows 下也可以：

```bash
python .\app\barcode_defect_generator_qt5.py
```

---

## 5. 使用流程

### 步骤 1：准备输入图片

将待处理图片放入：

`data/inputs/`

支持格式：

- `.bmp`
- `.jpg`
- `.jpeg`
- `.png`
- `.webp`

如果有原始标注，可以放置同名 `.txt` 文件。

例如：

```text
data/inputs/
├─ 110739.bmp
├─ 110739.txt
├─ 110740.bmp
└─ 110740.txt
```

### 步骤 2：启动 Qt5 工具

运行：

```bash
python app/barcode_defect_generator_qt5.py
```

### 步骤 3：选择输入输出目录

界面中可直接：

- 选择输入图片目录
- 选择输出目录

默认建议：

- 输入目录：`data/inputs/`
- 输出目录：`outputs/`

### 步骤 4：识别并筛选高质量条形码 ROI

点击：

- `1. 识别并筛选高匹配条形码ROI`

工具会：

1. 自动提取每张图的条形码 ROI
2. 计算匹配分数
3. 计算平均阈值
4. 保留平均阈值以上图片作为中间层

界面会显示：

- 输入原图数量
- 平均阈值
- 中间层保留数量
- 当前预览数量

### 步骤 5：选择缺陷类型

在左侧 `可选缺陷类型（多选）` 区域勾选希望合成的缺陷类别。

支持：

- 单选
- 多选

### 步骤 6：生成 Preview

点击：

- `2. 生成缺陷预览`

工具会：

1. 在条形码 ROI 内部随机贴入缺陷
2. 显示当前生成结果
3. 绘制 ROI 框与缺陷框
4. 显示中文缺陷类别名（不乱码）

### 步骤 7：人工快速筛选

在右下角 `当前图片缺陷列表` 中：

1. 选择不合适缺陷
2. 点击 `删除选中缺陷并更新标注`

工具会同步：

- 删除当前缺陷
- 重绘 preview
- 更新最终标注内容

### 步骤 8：保存结果

点击：

- `3. 保存输出到四个目录`

默认会输出到：

`outputs/`

输出内容包括：

```text
outputs/
├─ original/
├─ generated/
├─ labels/
├─ roi_preview/
└─ session_meta.csv
```

---

## 6. 输出结果说明

### `original/`

- 原始图片

### `generated/`

- 缺陷合成后的图片

### `labels/`

- YOLO 标注文件
- 包含保留的原始标注与新增缺陷标注

### `roi_preview/`

- 带 ROI 框与中文缺陷标签的预览图

### `session_meta.csv`

- 当前会话输出记录
- 包括分数、ROI 坐标、缺陷数量等信息

---

## 7. 中文显示说明

本工具不使用 `cv2.putText()` 绘制中文，而是使用：

- `Pillow.ImageDraw`
- Windows 中文字体

因此可稳定显示中文，例如：

- `0:条形码杂质`
- `1:罐身划痕`

若中文显示异常，请检查系统字体是否存在：

- `C:/Windows/Fonts/msyh.ttc`
- `C:/Windows/Fonts/simsun.ttc`
- `C:/Windows/Fonts/simhei.ttf`

---

## 8. 常见问题

### Q1：启动时报 `No module named PyQt5`

安装：

```bash
pip install PyQt5
```

### Q2：启动时报 `No module named cv2`

安装：

```bash
pip install opencv-python
```

### Q3：界面里没有缺陷类型

请检查目录：

`data/defect_patches/`

其中应存在按类别组织的 PNG 缺陷素材。

### Q4：识别后中间层数量太少

说明当前平均阈值筛选较严格。

后续可以继续迭代为：

- 手动阈值
- 中位数阈值
- 固定阈值

### Q5：部分缺陷不自然

可在 preview 阶段手动删除。

---

## 9. 后续迭代建议

建议后续在本仓库继续补充：

1. 阈值调节控件
2. 当前图片重新生成缺陷
3. 缩略图列表
4. 鼠标点击直接删除缺陷
5. train/val 自动拆分
6. 导出工程会话配置

---

## 10. 快速启动清单

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动程序

```bash
python app/barcode_defect_generator_qt5.py
```

### 操作顺序

1. 放入输入图片到 `data/inputs/`
2. 启动程序
3. 选择输入与输出目录
4. 点击 `识别并筛选高匹配条形码ROI`
5. 勾选缺陷类别
6. 点击 `生成缺陷预览`
7. 人工删除不合适缺陷
8. 保存输出结果
