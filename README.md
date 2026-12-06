# question-split 试卷分题工具 · 交接文档

纯本地传统管线（无大模型）的试卷题目自动框选/切割工具：OCR 识别题号序列 → 自动定界画框 → 按框切割成单题图片 + 题目 CSV，可选手写字迹消除。

## 快速开始

```
python output_qt.py
```

界面操作：把试卷照片**拖进窗口**（或点"浏览"，支持多张）→ 选题型/预处理 → **开始处理** → 预览区可微调框线 → **保存修改** 或 **保存并消除字迹**。

## 依赖环境

### 主程序（框选/切割，必装）
用**同一个 Python** 运行 `output_qt.py`，并给它装齐以下包（OCR 子进程用的就是这个解释器）：

```
pip install PyQt5 numpy opencv-python "pillow>=9.1" rapidocr-onnxruntime
```

- Python 版本：3.7 及以上均可（开发验证在 3.7 + PyQt5 5.9；新版 PyQt5 也兼容）
- 无需联网、无需大模型 API，RapidOCR 模型文件随 pip 包自带
- **GPU 自动优先**：所有 OCR 调用默认请求 CUDA，机器上有 NVIDIA 显卡且装了 `onnxruntime-gpu`（版本需匹配 CUDA/cuDNN）就走 GPU 推理；否则自动回落 CPU，无需任何配置、不会报错

### 字迹消除（可选功能，"保存并消除字迹"按钮才需要）
额外需要一个装了 **torch** 的 Python（CPU 版即可；有 NVIDIA 显卡可装 CUDA 版，模型会自动用 GPU，速度快很多）：

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU 版
pip install torch torchvision                                                     # CUDA 版(默认源即带CUDA)
```

- 设备自动选择：`torch.cuda.is_available()` 为真走 GPU，否则 CPU（代码内置，无需配置）

- 程序启动时自动探测本机哪个 Python 带 torch（候选列表在 `output_qt.py` 顶部 `_TORCH_CANDIDATES`，可按需增删；最简单的做法是把 torch 装进跑主程序的同一个 Python）
- 模型权重已随本目录 `handwriting\remove\checkpoints\best.pth` 提供，无需另外下载
- 不装 torch 不影响其他所有功能，只是该按钮会提示找不到环境

## 目录结构

```
question-split\
├── output_qt.py          ← 唯一入口(Qt界面GUI)
├── output\               ← 默认输出目录(自动创建): 画框整图 + 每题切图文件夹 + 题目CSV
├── frame\                ← 画框算法(核心)
│   ├── add_frame2.py     ←   选择题算法【唯一出处】: 清洗→OCR→题号校验→定界→画黑框
│   ├── Eng_frame.py      ←   英语大题算法: 判定英语卷→找"第X节/部分"与A-G篇章→画红框
│   └── add_frame2_qt.py  ←   旧版界面(保留参考, 功能已全部并入 output_qt)
├── split\                ← 预处理切分模块(多页照片拼长图用)
│   ├── scan.py           ←   scan2: 透视摆正 + 扫描王风格增强
│   ├── split_2.py        ←   imread_cn(中文路径读图)/deskew纠偏/split_pages左右两页切分
│   ├── cut_bumf.py       ←   cut_and_trim裁边 / stitch_long首尾拼接长图
│   ├── split4_demo.py    ←   split_row4 横排四页切分
│   └── split_join_qt.py  ←   旧版独立"切分拼接"界面(功能已并入 output_qt)
└── handwriting\          ← 手写字迹消除(PmrNet模型)
    └── remove\
        ├── erase_batch.py    ← 批量擦除入口(output_qt 调用的就是它):
        │                        分份滑窗擦除 → scan3 清残影 → 存png
        ├── checkpoints\best.pth  ← 模型权重(勿删!)
        ├── model.py / part_jion.py  ← 网络结构 / 滑窗拼接
        ├── bin\scan3.py      ← 残影清理(推白)
        ├── annotate_gui.py   ← 人工标注/单图验证界面(参考实现)
        └── train.py / dataset.py  ← 训练代码(仅重训模型时用)
```

## 功能说明（output_qt.py）

### 处理流程
1. **输入**：一张或多张试卷照片（浏览多选或直接拖入窗口）。
2. **预处理**（下拉选择）：
   - 二切分(默认)/四切分/不切分。多张图或选了切分时自动启用：
     每张 scan2 增强 → 纠偏 → 切页 → 裁边 → 按顺序首尾拼成一张长图。
3. **题型**（下拉选择）：
   - 自动识别：按 OCR 文本字母占比判断走下面哪套；
   - 选择题：`add_frame2.process` —— 颜色清洗(红蓝笔迹涂白) → 分条带两相位 RapidOCR → 题号序列校验(支持编号分段重启/段内跳号/OCR误读容错/缺口救援) → 行墨迹谷底定界 → 黑框(线宽2)；
   - 英语大题：`Eng_frame.process_eng` —— 按"第X节/部分"与 A-G 篇章标记分段 → 红框(线宽3)。英语卷题号分段重复，只框大题不框小题。
4. 完成后框线以数据形式叠加显示，可编辑。

### 界面操作
| 操作 | 说明 |
|---|---|
| 拖动框线 | 鼠标靠近分界线变↕，按住拖动（相邻框共享该边，最上/最下边也可拖） |
| 加框 | 进入加框模式后在图上点击补一条分界线 |
| Ctrl+Z | 撤销加框/拖动（快照栈，上限100步） |
| Ctrl+滚轮 | 缩放预览 0.2~8 倍（1倍=适应宽度；不按Ctrl时滚轮照常滚动） |
| 保存修改 | 框线画回原图存输出路径；同时**按框切割**：每题一张存进 `output\<输入图名>\`，按识别到的题号命名（无题号则"框N"），同文件夹生成 `题目.csv` |
| 保存并消除字迹 | 同上流程但文件夹为 `<输入图名>_remove\`，切完后逐张跑 PmrNet 擦除手写字迹 + scan3 清残影，成功则同名 png 替换 jpg |

### 题目.csv 格式
列：`题目序号 / 题目类型 / 大题题目内容`（utf-8-sig，Excel 直接打开不乱码）。
- 大题内容只写标题行（如"一、复习巩固"），不带指导语/题干；
- 没识别到大题（无红框）时大题列留空；
- 英语大题模式下每个红框一行。

### 架构要点（改代码前必读）
- GUI 主进程**不加载 OCR/torch**：算法跑在 `output_qt.py --pipeline` 子进程，字迹消除跑在 `erase_batch.py` 子进程——原生崩溃不拖垮界面，OCR 崩溃自动重试2次，另有180s无输出看门狗。
- 子进程→GUI 行协议：`PROG done/total`、`DONE n`、`BDS 框顶y列表`、`PREP 长图路径`、`META <json>`（题号/框内文本/大题区元数据，供切割与CSV）。
- **算法唯一出处是 `frame\add_frame2.py`**：只允许通用规则，禁止针对单张图写死；"序号行是分题核心，序号行及其全部内容必须同框"。
- 界面代码保持了**旧版 PyQt5（5.9.x）兼容**：不用 `QProcess.isRunning()`、`QMimeData.urlCount()` 等 Qt5.14+ 新 API（老版本里调用会在槽函数抛未捕获异常直接闪退）。新版 PyQt5 向下兼容，装新装旧都能跑；改界面代码时请继续避开这些新 API。
- 相对路径统一按 `frame\` 解析成绝对路径；子进程 cwd 锁死，双击启动不受影响。
- `split4_demo.py` 顶部会污染 `sys.path`（插入不兼容的 libs 新版numpy），output_qt 导入后立刻剔除——动预处理链时保留这段防御。

## 常见问题
- **双击闪退/无窗口**：看同目录 `error_resons.log`——日志**只在报错时才生成**（正常跑完不产生任何日志文件），内容含出错时间、错误详情和报错前的最近界面日志。
- **进度条一直"满格"闪动**：那是忙碌动画（OCR 较慢，长图数分钟属正常），看日志区滚动判断是否卡死。
- **字迹消除提示找不到 torch 环境**：把 torch 装进运行主程序的同一个 Python（见"依赖环境"），或把已装 torch 的 Python 完整路径加进 `output_qt.py` 顶部 `_TORCH_CANDIDATES` 列表。
- **切图命名成"框N"**：该题题号行 OCR 漏检，可在预览区用"加框/拖动"修正框线后重新保存。
