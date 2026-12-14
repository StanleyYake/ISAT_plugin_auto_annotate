"""Real ISAT integration on two disposable image copies; set ISAT_TEST_IMAGE1/2."""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
from ISAT.widgets import mainwindow as mw

mw.CheckLatestVersionThread.start = lambda self: None
app = QtWidgets.QApplication([])
main = mw.MainWindow()
main.cfg['software']['auto_save'] = False
main.category_color_dict['BMS'] = '#ef2929'
plugin = next(p for p in main.plugin_manager.plugins if p.get_plugin_name() == 'Sam3LoraBatteryPlugin')
plugin.enable_plugin()
assert plugin.auto_predict.isChecked()
plugin.auto_predict.setChecked(False)
plugin.device.setCurrentText(os.environ.get('ISAT_TEST_DEVICE', 'cuda'))
all_classes = os.environ.get('ISAT_TEST_ALL') == '1'
for row in range(plugin.table.rowCount()):
    category = plugin.table.item(row, 0).text()
    if all_classes:
        main.category_color_dict[category] = '#ef2929'
    plugin.table.item(row, 0).setCheckState(QtCore.Qt.Checked if all_classes or row == 0 else QtCore.Qt.Unchecked)
root = Path(tempfile.mkdtemp(prefix='isat_persistent_test_'))
names = []
for i, key in enumerate(('ISAT_TEST_IMAGE1', 'ISAT_TEST_IMAGE2')):
    src = Path(os.environ[key]).resolve(strict=True)
    dst = root / ('img{}{}'.format(i, src.suffix))
    shutil.copy2(str(src), str(dst))
    names.append(dst.name)
main.image_root = main.label_root = str(root)
main.files_list = names
main.files_dock_widget.update_widget()
main.show_image(0)
assert main.load_finished and main.current_label is not None
applied = []
started = [time.monotonic()]
errors = []
def fail(parent, title, body, *args):
    errors.append(str(title) + ': ' + str(body))
    print('WARNING', errors[-1], flush=True)
    app.exit(2)
    return QtWidgets.QMessageBox.Ok
QtWidgets.QMessageBox.warning = fail
real_apply = plugin.apply_predictions
def apply(meta):
    try:
        before = time.monotonic()
        real_apply(meta)
        pid = int(plugin.process.processId())
        applied.append((Path(meta['image']).name, pid, meta['inference_seconds'], before - started[-1], len(main.polygons)))
        print('APPLIED', applied[-1], flush=True)
        assert len(main.polygons) > 0
        if len(applied) == 1:
            main.save()
            plugin.auto_predict.setChecked(True)
            def switch():
                started.append(time.monotonic())
                main.show_image(1)
            QtCore.QTimer.singleShot(100, switch)
        elif len(applied) == 2:
            assert applied[0][1] == pid, 'model process was reloaded'
            assert applied[0][0] != applied[1][0], 'did not switch images'
            main.save()
            plugin.auto_predict.setChecked(False)
            main.show_image(0)
            QtCore.QTimer.singleShot(1500, verify)
    except Exception:
        import traceback
        traceback.print_exc()
        app.exit(3)
def verify():
    try:
        assert not errors, errors
        assert len(applied) == 2 and plugin.active is None and plugin.pending is None, 'automatic prediction did not stop'
        assert plugin.process is not None and plugin.process.state() == QtCore.QProcess.Running
        assert json.loads((root / 'img0.json').read_text(encoding='utf-8'))['objects']
        pid = int(plugin.process.processId())
        plugin.disable_plugin()
        assert plugin.process is None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError('worker process not released')
        print('PASS persistent worker reused; auto switch; off stops; saved; shutdown frees worker', flush=True)
        app.exit(0)
    except Exception:
        import traceback
        traceback.print_exc()
        app.exit(4)
plugin.apply_predictions = apply
QtCore.QTimer.singleShot(100, plugin.start_prediction)
QtCore.QTimer.singleShot(600000, lambda: app.exit(5))
code = app.exec_()
print('EXIT', code, flush=True)
sys.stdout.flush()
os._exit(code)
