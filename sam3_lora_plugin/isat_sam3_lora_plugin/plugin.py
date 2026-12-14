"""ISAT dock candidate: text prompts, isolated worker and manual review."""
import json
import os
import shutil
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
        self.active = None
        self.pending = None
        self.worker_key = None
        self.output_buffer = b''
        self.sequence = 0
        self.auto_generation = 0
        self.last_image = None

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
        self.auto_predict = QtWidgets.QCheckBox('切换图片后自动预测')
        self.auto_predict.setChecked(True)
        self.auto_predict.toggled.connect(self.auto_toggled)
        form.addRow('自动预测', self.auto_predict)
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
        try:
            self.last_image = self.current_image()
        except (ValueError, OSError, TypeError, IndexError):
            self.last_image = None

    def disable_plugin(self):
        self.enabled = False
        self.pending = None
        self.auto_generation += 1
        self.stop_worker()
        if self.arrays is not None:
            self.arrays.close()
            self.arrays = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None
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

    def application_shutdown_event(self):
        self.disable_plugin()

    def get_plugin_author(self): return 'Local candidate'
    def get_plugin_version(self): return '0.3.0'
    def get_plugin_description(self): return 'SAM3 LoRA 文本预测、自动加入画布与去重'

    def current_image(self):
        if self.mainwindow.current_index is None:
            raise ValueError('请先打开图片')
        return Path(self.mainwindow.image_root, self.mainwindow.files_list[self.mainwindow.current_index]).resolve(strict=True)

    def auto_toggled(self, enabled):
        self.auto_generation += 1
        if not enabled and self.pending is not None and self.pending['auto']:
            self.pending = None
        self.state.setText('自动切图预测已开启' if enabled else '自动切图预测已关闭')

    def after_image_open_event(self):
        if not self.enabled:
            return
        try:
            image = self.current_image()
        except (ValueError, OSError, TypeError, IndexError):
            return
        changed = image != self.last_image
        self.last_image = image
        if changed and self.auto_predict.isChecked() and getattr(self.mainwindow, 'load_finished', False):
            generation = self.auto_generation
            QtCore.QTimer.singleShot(0, lambda: self.auto_start(image, generation))

    def auto_start(self, image, generation):
        if not self.enabled or not self.auto_predict.isChecked() or generation != self.auto_generation:
            return
        try:
            if self.current_image() == image:
                self.start_prediction(auto=True)
        except (ValueError, OSError, TypeError, IndexError):
            return

    def start_prediction(self, auto=False):
        if not self.enabled:
            return
        try:
            image = self.current_image()
            rows = [(self.table.item(i, 0).text(), self.table.item(i, 1).text())
                    for i in range(self.table.rowCount()) if self.table.item(i, 0).checkState() == QtCore.Qt.Checked]
            queries = validate_mapping(rows)
            unknown = [q['category'] for q in queries if q['category'] not in self.mainwindow.category_color_dict]
            if unknown:
                raise ValueError('请先在 ISAT 类别设置中添加或取消勾选: ' + ', '.join(unknown))
            paths = {key: str(Path(edit.text()).resolve(strict=True)) for key, edit in self.paths.items()}
            if not Path(paths['repo']).is_dir() or not all(Path(v).is_file() for k, v in paths.items() if k != 'repo'):
                raise ValueError('请检查路径：仓库应为目录，其余路径应为文件')
            model_key = [paths['python'], paths['repo'], self.device.currentText()]
            for key in ('config', 'checkpoint', 'adapter', 'sdpa_patch'):
                st = Path(paths[key]).stat()
                model_key.append((paths[key], st.st_size, st.st_mtime_ns))
            stat = image.stat()
            request = dict(paths, image=str(image), image_stat={'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns},
                           queries=queries, device=self.device.currentText(), confidence=self.confidence.value(),
                           threads=4, max_per_class=200)
            item = {'request': request, 'key': tuple(model_key), 'auto': bool(auto),
                    'generation': self.auto_generation}
            if self.active is not None:
                self.pending = item
                self.state.setText('正在预测；已排队最新图片，旧结果不会写入。')
            else:
                self.dispatch(item)
        except Exception as exc:
            self.state.setText('无法启动预测: ' + str(exc))
            if not auto:
                QtWidgets.QMessageBox.warning(self.dock, '无法启动预测', str(exc))

    def dispatch(self, item):
        if not self.enabled:
            return
        if self.process is not None and self.worker_key != item['key']:
            self.stop_worker()
        if self.temp is None:
            self.temp = tempfile.TemporaryDirectory(prefix='isat_sam3_lora_')
        self.sequence += 1
        item['id'] = self.sequence
        item['directory'] = Path(tempfile.mkdtemp(prefix='request_', dir=self.temp.name))
        request_path = item['directory'] / 'request.json'
        request_path.write_text(json.dumps(item['request'], ensure_ascii=False), encoding='utf-8')
        self.active = item
        command = {'command': 'predict', 'id': item['id'], 'request': str(request_path),
                   'output': str(item['directory'])}
        item['command'] = (json.dumps(command, ensure_ascii=False) + '\n').encode('utf-8')
        if self.process is None:
            process = QtCore.QProcess(self.dock)
            self.process = process
            self.worker_key = item['key']
            self.output_buffer = b''
            env = QtCore.QProcessEnvironment.systemEnvironment()
            if item['request']['device'] == 'cpu':
                env.insert('CUDA_VISIBLE_DEVICES', '')
            env.insert('OMP_NUM_THREADS', '4')
            env.insert('MKL_NUM_THREADS', '4')
            process.setProcessEnvironment(env)
            process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            process.readyReadStandardOutput.connect(self.read_output)
            process.finished.connect(self.worker_finished)
            process.errorOccurred.connect(self.process_error)
            process.started.connect(self.send_active)
            process.setProgram(item['request']['python'])
            process.setArguments(['-u', str(Path(__file__).with_name('worker.py')), '--serve'])
            self.state.setText('首次加载模型中；完成后将保持加载。')
            process.start()
        else:
            self.state.setText('复用已加载模型，正在预测当前图片。')
            self.send_active()

    def send_active(self):
        if self.active is not None and self.process is not None:
            self.process.write(self.active['command'])

    def read_output(self):
        if self.process is None:
            return
        self.output_buffer += bytes(self.process.readAllStandardOutput())
        while b'\n' in self.output_buffer:
            line, self.output_buffer = self.output_buffer.split(b'\n', 1)
            text = line.decode('utf-8', errors='replace').strip()
            if text.startswith('@@ISAT_SAM3@@'):
                try:
                    self.worker_message(json.loads(text[len('@@ISAT_SAM3@@'):]))
                except Exception as exc:
                    self.state.setText('推理消息处理失败: ' + str(exc))
            elif text:
                self.state.setText(text[-1000:])

    def worker_message(self, message):
        kind = message.get('type')
        if kind == 'loading':
            self.state.setText('正在加载模型；后续图片会复用。')
            return
        if kind not in ('result', 'error') or self.active is None or message.get('id') != self.active['id']:
            return
        item = self.active
        self.active = None
        stale_auto = item['auto'] and (not self.auto_predict.isChecked() or item['generation'] != self.auto_generation)
        try:
            current = self.current_image() if self.enabled else None
            stale = (not self.enabled or stale_auto or self.pending is not None or
                     current != Path(item['request']['image']))
            if stale:
                self.state.setText('图片或请求已变化，旧结果已跳过。')
            elif kind == 'error':
                raise RuntimeError(message.get('message', '推理失败'))
            else:
                meta = json.loads((item['directory'] / 'result.json').read_text(encoding='utf-8'))
                self.arrays = np.load(str(item['directory'] / 'predictions.npz'), allow_pickle=False)
                self.records = []
                for i, prediction in enumerate(meta['predictions']):
                    masks, scores = self.arrays['masks_{}'.format(i)], self.arrays['scores_{}'.format(i)]
                    if len(masks) != len(scores):
                        raise ValueError('掩码与分数数量不一致')
                    for mask, score in zip(masks, scores):
                        self.records.append((prediction['category'], float(score), mask))
                self.apply_predictions(meta)
                self.state.setText(self.state.text() + ' 推理 {:.2f} 秒，模型保持加载。'.format(message.get('inference_seconds', 0)))
        except Exception as exc:
            self.state.setText('预测失败: ' + str(exc))
            if self.enabled and not item['auto']:
                QtWidgets.QMessageBox.warning(self.dock, '预测失败', str(exc))
        finally:
            if self.arrays is not None:
                self.arrays.close()
                self.arrays = None
            self.records = []
            shutil.rmtree(str(item['directory']), ignore_errors=True)
        if self.pending is not None and self.enabled:
            pending, self.pending = self.pending, None
            if not pending['auto'] or (self.auto_predict.isChecked() and pending['generation'] == self.auto_generation):
                self.dispatch(pending)

    def process_error(self, error):
        if self.process is not None and self.process.state() == QtCore.QProcess.NotRunning:
            self.worker_finished(-1, QtCore.QProcess.CrashExit)

    def worker_finished(self, code, status):
        if self.process is None:
            return
        self.read_output()
        process, self.process = self.process, None
        self.worker_key = None
        process.deleteLater()
        item, self.active = self.active, None
        self.pending = None
        if item is not None:
            shutil.rmtree(str(item['directory']), ignore_errors=True)
        if self.enabled:
            self.state.setText('模型进程已退出（{}）；下次预测将重新加载。'.format(code))

    def stop_worker(self):
        if self.process is None:
            self.active = None
            self.worker_key = None
            return
        process, self.process = self.process, None
        for signal in (process.readyReadStandardOutput, process.finished, process.errorOccurred, process.started):
            try:
                signal.disconnect()
            except (TypeError, RuntimeError):
                pass
        if process.state() != QtCore.QProcess.NotRunning:
            process.kill()
            process.waitForFinished(5000)
        process.deleteLater()
        if self.active is not None:
            shutil.rmtree(str(self.active['directory']), ignore_errors=True)
        self.active = None
        self.worker_key = None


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
