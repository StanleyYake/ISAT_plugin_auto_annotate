"""ISAT dock candidate: text prompts, isolated worker and manual review."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets
from ISAT.widgets.plugin_base import PluginBase

from .mapping import DEFAULT_PROMPTS, validate_mapping
from .dedup import filter_duplicates

ROOT = '/media/yake/MyData/YOLOv8_runs_weights_datasets/YOLOv8_datasets/Battery_Disassembly'
RUN = ROOT + '/sam3_lora_run_20261207'
DEFAULTS = {
    'python': '/media/yake/MyData/MyConda/envs/sam3_lora_py312_final/bin/python',
    'repo': ROOT + '/SAM3_LoRA-b0050de84d1e5268e3dcd6f53a60aa0dde88ed08',
    'config': RUN + '/combined_full_100epoch.yaml',
    'checkpoint': '/home/yake/Documents/ISAT_with_segment_anything/ISAT/checkpoints/sam3.pt',
    'adapter': RUN + '/full_100epoch_milestones_v1/epoch_100_lora.pt',
    'sdpa_patch': RUN + '/sdpa_lora_patch.py',
}


class _PluginDock(QtWidgets.QDockWidget):
    def __init__(self, title, parent, on_closed):
        super().__init__(title, parent)
        self.on_closed = on_closed

    def closeEvent(self, event):
        super().closeEvent(event)
        if event.isAccepted():
            self.on_closed()


class Sam3LoraBatteryPlugin(PluginBase):
    def __init__(self):
        super().__init__()
        self.process = None
        self.temp = None
        self.records = []
        self.arrays = None
        self.request = None

    def init_plugin(self, mainwindow):
        self.mainwindow = mainwindow
        self.dock = _PluginDock('SAM3 LoRA 文本辅助标注', mainwindow, self.dock_closed)
        # A parented but unregistered dock otherwise appears at (0, 0) when
        # the main window is shown, even though this plugin is disabled.
        self.dock.hide()
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        form = QtWidgets.QFormLayout()
        self.paths = {}
        for key, label in [('python', '推理 Python'), ('repo', '训练仓库'), ('config', 'LoRA 配置'),
                           ('checkpoint', 'SAM3 基础权重'), ('adapter', 'LoRA 权重'), ('sdpa_patch', 'SDPA 适配')]:
            edit = QtWidgets.QLineEdit(DEFAULTS[key])
            self.paths[key] = edit
            form.addRow(label, edit)
        self.device = QtWidgets.QComboBox()
        self.device.addItems(['cuda', 'cpu'])
        self.confidence = QtWidgets.QDoubleSpinBox()
        self.confidence.setRange(0.01, 0.99)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(0.5)
        self.deduplicate = QtWidgets.QCheckBox('过滤重复预测及已有标注')
        self.deduplicate.setChecked(True)
        self.cross_class = QtWidgets.QCheckBox('互斥细分类也去重')
        self.cross_class.setChecked(True)
        self.duplicate_iou = QtWidgets.QDoubleSpinBox()
        self.duplicate_iou.setRange(0.50, 0.99)
        self.duplicate_iou.setSingleStep(0.05)
        self.duplicate_iou.setValue(0.80)
        form.addRow('推理设备', self.device)
        form.addRow('置信度阈值', self.confidence)
        form.addRow('自动去重', self.deduplicate)
        form.addRow('跨类别', self.cross_class)
        form.addRow('去重 IoU', self.duplicate_iou)
        layout.addLayout(form)
        self.table = QtWidgets.QTableWidget(len(DEFAULT_PROMPTS), 2)
        self.table.setHorizontalHeaderLabels(['标注类别', '英文提示词（可编辑）'])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for row, (category, prompt) in enumerate(DEFAULT_PROMPTS):
            label = QtWidgets.QTableWidgetItem(category)
            label.setFlags(label.flags() | QtCore.Qt.ItemIsUserCheckable)
            label.setCheckState(QtCore.Qt.Checked)
            self.table.setItem(row, 0, label)
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(prompt))
        layout.addWidget(self.table)
        self.run_button = QtWidgets.QPushButton('预测当前图片')
        self.run_button.clicked.connect(self.start_prediction)
        layout.addWidget(self.run_button)
        self.state = QtWidgets.QLabel('预测完成后自动加入画布；请检查类别和边界。')
        self.state.setWordWrap(True)
        layout.addWidget(self.state)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)
        self.dock.setWidget(scroll)

    def enable_plugin(self):
        if self.enabled:
            return
        self.mainwindow.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.dock)
        self.enabled = True
        self.dock.show()

    def disable_plugin(self):
        self.enabled = False
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self.process.terminate()
        self.dock.hide()
        self.mainwindow.removeDockWidget(self.dock)
        self.dock.setParent(None)

    def dock_closed(self):
        self.disable_plugin()
        # Keep ISAT's plugin-manager checkbox consistent with the dock X.
        manager = getattr(self.mainwindow, 'plugin_manager', None)
        dialog = getattr(self.mainwindow, 'plugin_manager_dialog', None)
        if manager is None or dialog is None or self not in manager.plugins:
            return
        row = manager.plugins.index(self)
        checkbox = dialog.tableWidget.cellWidget(row, 0)
        if checkbox is not None:
            blocker = QtCore.QSignalBlocker(checkbox)
            checkbox.setChecked(False)
            del blocker

    def get_plugin_author(self): return 'Local candidate'
    def get_plugin_version(self): return '0.2.2'
    def get_plugin_description(self): return 'SAM3 LoRA 文本预测、自动加入画布与去重'

    def current_image(self):
        if self.mainwindow.current_index is None:
            raise ValueError('请先打开图片')
        return Path(self.mainwindow.image_root, self.mainwindow.files_list[self.mainwindow.current_index]).resolve(strict=True)

    def start_prediction(self):
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            return
        try:
            image = self.current_image()
            rows = [(self.table.item(i, 0).text(), self.table.item(i, 1).text())
                    for i in range(self.table.rowCount()) if self.table.item(i, 0).checkState() == QtCore.Qt.Checked]
            queries = validate_mapping(rows)
            unknown = [q['category'] for q in queries if q['category'] not in self.mainwindow.category_color_dict]
            if unknown:
                raise ValueError('请先在 ISAT 类别设置中添加: ' + ', '.join(unknown))
            paths = {key: str(Path(edit.text()).resolve(strict=True)) for key, edit in self.paths.items()}
            if not Path(paths['repo']).is_dir() or not all(Path(v).is_file() for k, v in paths.items() if k != 'repo'):
                raise ValueError('请检查路径：仓库应为目录，其余路径应为文件')
            if self.arrays is not None:
                self.arrays.close()
                self.arrays = None
            if self.temp is not None:
                self.temp.cleanup()
            self.temp = tempfile.TemporaryDirectory(prefix='isat_sam3_lora_')
            stat = image.stat()
            self.request = dict(paths, image=str(image), image_stat={'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns},
                                queries=queries, device=self.device.currentText(), confidence=self.confidence.value(),
                                threads=4, max_per_class=200)
            request_path = Path(self.temp.name, 'request.json')
            request_path.write_text(json.dumps(self.request, ensure_ascii=False), encoding='utf-8')
            self.process = QtCore.QProcess(self.dock)
            env = QtCore.QProcessEnvironment.systemEnvironment()
            if self.request['device'] == 'cpu':
                env.insert('CUDA_VISIBLE_DEVICES', '')
            env.insert('OMP_NUM_THREADS', '4')
            env.insert('MKL_NUM_THREADS', '4')
            self.process.setProcessEnvironment(env)
            self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self.process.readyReadStandardOutput.connect(self.read_output)
            self.process.finished.connect(self.finished)
            self.process.errorOccurred.connect(self.process_error)
            self.process.setProgram(paths['python'])
            self.process.setArguments([str(Path(__file__).with_name('worker.py')), '--request', str(request_path), '--output', self.temp.name])
            self.run_button.setEnabled(False)
            self.state.setText('独立推理进程正在启动；切换图片后结果不会被写入。')
            self.process.start()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.dock, '无法启动预测', str(exc))

    def read_output(self):
        text = bytes(self.process.readAllStandardOutput()).decode('utf-8', errors='replace').strip()
        if text:
            self.state.setText(text[-1200:])

    def process_error(self, error):
        if self.process is not None and self.process.state() == QtCore.QProcess.NotRunning:
            self.run_button.setEnabled(True)
            self.state.setText('推理进程无法启动: ' + self.process.errorString())

    def finished(self, code, status):
        self.read_output()
        self.run_button.setEnabled(True)
        if not self.enabled:
            return
        if code != 0 or status != QtCore.QProcess.NormalExit:
            QtWidgets.QMessageBox.warning(self.dock, '预测失败', self.state.text()[-2000:])
            return
        try:
            meta = json.loads(Path(self.temp.name, 'result.json').read_text(encoding='utf-8'))
            if self.current_image() != Path(meta['image']):
                raise ValueError('当前图片已经切换；本次结果不应用于新图片')
            stat = self.current_image().stat()
            if stat.st_size != meta['image_stat']['size'] or stat.st_mtime_ns != meta['image_stat']['mtime_ns']:
                raise ValueError('图片已变化，请重新预测')
            self.arrays = np.load(str(Path(self.temp.name, 'predictions.npz')), allow_pickle=False)
            self.records = []
            for i, prediction in enumerate(meta['predictions']):
                masks, scores = self.arrays['masks_{}'.format(i)], self.arrays['scores_{}'.format(i)]
                if len(masks) != len(scores):
                    raise ValueError('掩码与分数数量不一致')
                for mask, score in zip(masks, scores):
                    self.records.append((prediction['category'], float(score), mask))
            self.apply_predictions(meta)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.dock, '结果不可用', str(exc))

    def existing_masks(self, original_size, inference_size):
        import cv2
        width, height = original_size
        target_w, target_h = inference_size
        masks = []
        for polygon in self.mainwindow.polygons:
            obj = polygon.to_object()
            if obj is None or obj.category == '__background__' or len(obj.segmentation) < 3:
                continue
            points = np.asarray(obj.segmentation, dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                raise ValueError('画布中存在无效轮廓，无法安全去重')
            points[:, 0] *= target_w / float(width)
            points[:, 1] *= target_h / float(height)
            points = np.rint(points).astype(np.int32)
            mask = np.zeros((target_h, target_w), dtype=np.uint8)
            cv2.fillPoly(mask, [points], 1)
            masks.append((obj.category, 1.0, mask))
        return masks

    def apply_predictions(self, meta):
        import cv2
        if self.current_image() != Path(meta['image']):
            raise ValueError('图片已切换，未加入任何标注')
        stat = self.current_image().stat()
        if stat.st_size != meta['image_stat']['size'] or stat.st_mtime_ns != meta['image_stat']['mtime_ns']:
            raise ValueError('图片已变化，未加入任何标注')
        missing = [c for c, _, _ in self.records if c not in self.mainwindow.category_color_dict]
        if missing:
            raise ValueError('ISAT 类别已变更: ' + ', '.join(sorted(set(missing))))
        if self.mainwindow.scene.current_graph is not None:
            raise ValueError('请先完成当前正在绘制的标注')
        selected = self.records
        stats = {'existing': 0, 'new': 0, 'empty': 0}
        if self.deduplicate.isChecked():
            existing = self.existing_masks(meta['original_size'], meta['inference_size'])
            selected, stats = filter_duplicates(selected, existing, self.duplicate_iou.value(), self.cross_class.isChecked())
        width, height = meta['original_size']
        before = len(self.mainwindow.polygons)
        try:
            for category, score, mask in selected:
                full = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
                self.add_mask(full, score, category)
        finally:
            if len(self.mainwindow.polygons) > before and hasattr(self.mainwindow, 'set_saved_state'):
                self.mainwindow.set_saved_state(False)
        self.state.setText('预测 {}，加入候选 {}，去除重复 {}（已有 {} / 新预测 {}）；请检查画布。'.format(
            len(self.records), len(selected), stats['existing'] + stats['new'], stats['existing'], stats['new']))

    def add_mask(self, mask, score, category):
        main = self.mainwindow
        if hasattr(main, '_process_sam_masks'):
            main._process_sam_masks([mask], [score], category)
            return
        # Compatibility with the currently installed 1.5.2 package.
        from ISAT.widgets.polygon import Polygon
        from ISAT.configs import CONTOURMode
        contours, hierarchy = main.mask_to_polygon(mask)
        for index, contour in enumerate(contours):
            if len(contour) < 3: continue
            polygon = Polygon()
            main.scene.addItem(polygon)
            polygon.hover_alpha = int(main.cfg['software']['polygon_alpha_hover'] * 255)
            polygon.nohover_alpha = int(main.cfg['software']['polygon_alpha_no_hover'] * 255)
            for point in contour:
                x, y = point[0]
                polygon.addPoint(QtCore.QPointF(max(0.1, x), max(0.1, y)))
            hole = main.scene.contour_mode == CONTOURMode.SAVE_ALL and hierarchy is not None and hierarchy[0][index][3] != -1
            name = '__background__' if hole else category
            group = 0 if hole else main.current_group
            polygon.set_drawed(name, group, False, '', QtGui.QColor(main.category_color_dict.get(name, '#6F737A')), len(main.polygons)+1)
            main.polygons.append(polygon)
            main.annos_dock_widget.listwidget_add_polygon(polygon)
        if main.group_select_mode == 'auto':
            main.current_group += 1
            main.categories_dock_widget.lineEdit_currentGroup.setText(str(main.current_group))
