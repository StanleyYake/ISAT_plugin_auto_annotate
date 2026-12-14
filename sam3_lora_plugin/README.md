# ISAT SAM3 LoRA 文本辅助标注插件

本目录是独立安装的 ISAT 插件，使用 SAM3 基座和 [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA) 训练的 LoRA 适配器进行文本提示实例分割。它与本仓库原有的 YOLO 检测框提示插件是两个独立插件。

## 功能

- 默认 CUDA 推理、11 个电池零件类别全选，可切换 CPU、取消类别和编辑英文提示词。
- 推理完成后自动将预测加入当前 ISAT 画布，不弹出逐项确认窗口。导入结果须人工检查，保存遵循 ISAT 的自动保存设置。
- 默认使用 mask IoU 0.80 去重：优先保留画布原有标注，新预测按分数从高到低保留；同类别以及紧固件、结构件、铜排各自的互斥细分类组参与比较。可调整阈值、关闭跨类别去重或关闭全部去重。
- QProcess 使用独立的推理 Python 环境。启动前、完成后均检查当前图片是否发生变化；不删除已有标注。

## 安装

在运行 ISAT 的 Python 环境中，从仓库根目录执行：

```bash
python -m pip install --no-deps ./sam3_lora_plugin
```

运行 ISAT，打开插件管理器，启用 `Sam3LoraBatteryPlugin`。已有的原 YOLO 插件不需要卸载。更换插件代码后，重启 ISAT 以确保加载新版本。

ISAT 环境需要 PyQt5、NumPy、Pillow 和 OpenCV。SAM3/LoRA 模型使用界面中指定的独立推理 Python 环境，需要 PyTorch、PyYAML、Pillow、NumPy 及 SAM3_LoRA 对应依赖；CUDA 版本的 PyTorch 与驱动须匹配。验证使用的 ISAT Python 为 3.8、独立推理 Python 为 3.12；其他版本需自行验证。

## 路径和使用

界面的默认路径针对原开发机器，其他机器请修改为实际文件：

1. 推理 Python：包含训练仓库及其依赖的 Python 可执行文件。
2. 训练仓库：与训练权重兼容的 SAM3_LoRA 仓库。开发环境使用提交 `b0050de84d1e5268e3dcd6f53a60aa0dde88ed08`。
3. LoRA 配置：训练配置 YAML；其 LoRA 模块配置必须与适配器一致。
4. SAM3 基础权重：完整 SAM3 检查点，不能用仅包含 LoRA 参数的文件代替。
5. LoRA 权重：训练得到的增量权重，如 `epoch_100_lora.pt`，而不是包含优化器等状态的恢复检查点。
6. SDPA 适配：可选择本目录 `support/sdpa_lora_patch.py`；此适配针对上述 SAM3_LoRA 版本，其他版本需要确认兼容性。

模型权重、训练仓库和数据集不包含在本项目中。类别名和提示词在 `isat_sam3_lora_plugin/mapping.py` 中预设；推理前，所有勾选类别必须存在于当前 ISAT 类别设置。使用不完整类别集时先取消不需要的勾选，或在 ISAT 类别设置中添加。

打开图片后勾选需要的类别，设置提示词、设备及阈值，点击“预测当前图片”。默认全选会同时预测所有列出的类别，可能更慢，也会增加误检；建议按实际任务取消无关类别。默认 CUDA 在设备不可用或显存不足时可能失败，可切换 CPU。每次预测均会重新加载模型。

## 使用限制

- 自动去重不会删除已有标注，也无法保证消除所有重复；跨类别高重叠时保留高分候选，高分不保证分类正确。电池包和内部零件等包含关系不跨组去重。
- 同一个 mask 的多轮廓、孔洞和缩放结果遵循当前 ISAT 的轮廓设置；小螺母和相邻零件应重点检查。
- 当前不支持批量撤销整个导入事务；自动保存开启时会遵循 ISAT 的自动保存行为。实际数据使用前请先用测试图片验证。
- 文本 LoRA 的结果不能证明 ISAT 点击提示或框提示的效果得到提升。

## 验证

```bash
python tests/test_dedup.py
```

使用实际 ISAT 的离屏生命周期测试需要 ISAT 和 PyQt5：

```bash
QT_QPA_PLATFORM=offscreen python tests/test_dock_lifecycle.py
```

开发环境已验证 CUDA、类别默认全选、自动导入、相同预测再次导入时过滤重复，以及隔离标注的保存和重开；其他设备、模型及标注场景需重新验证。
