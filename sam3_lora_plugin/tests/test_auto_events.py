"""Offscreen checks for automatic image events and stale results."""
import tempfile
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
from isat_sam3_lora_plugin.plugin import Sam3LoraBatteryPlugin

app = QtWidgets.QApplication([])
main = QtWidgets.QMainWindow()
root = Path(tempfile.mkdtemp(prefix='isat_auto_event_'))
for name in ('a.jpg', 'b.jpg', 'c.jpg'):
    (root / name).write_bytes(b'fake image')
main.image_root, main.files_list, main.current_index = str(root), ['a.jpg', 'b.jpg', 'c.jpg'], 0
main.load_finished = True
plugin = Sam3LoraBatteryPlugin()
plugin.init_plugin(main)
plugin.enable_plugin()
assert plugin.auto_predict.isChecked()
plugin.auto_predict.setChecked(False)
actions = []
plugin.start_prediction = lambda auto=False: actions.append((main.current_index, auto))
plugin.auto_predict.setChecked(True)
main.current_index = 1
plugin.after_image_open_event()
app.processEvents()
assert actions == [(1, True)]
plugin.after_image_open_event()
app.processEvents()
assert len(actions) == 1, 'refreshing same image must not predict again'
plugin.auto_predict.setChecked(False)
main.current_index = 2
plugin.after_image_open_event()
app.processEvents()
assert len(actions) == 1, 'switching while off must not predict'

plugin.auto_predict.setChecked(True)
gen = plugin.auto_generation
old_dir = root / 'old'
old_dir.mkdir()
plugin.active = {'id': 1, 'auto': True, 'generation': gen, 'directory': old_dir,
                 'request': {'image': str(root / 'b.jpg')}}
queued = {'auto': True, 'generation': gen, 'request': {'image': str(root / 'c.jpg')}}
plugin.pending = queued
dispatched = []
plugin.dispatch = lambda value: dispatched.append(value)
plugin.worker_message({'type': 'result', 'id': 1})
assert dispatched == [queued], 'latest pending image not dispatched'
assert not old_dir.exists(), 'stale result directory not cleaned'

off_dir = root / 'off'
off_dir.mkdir()
plugin.active = {'id': 2, 'auto': True, 'generation': gen, 'directory': off_dir,
                 'request': {'image': str(root / 'c.jpg')}}
plugin.auto_predict.setChecked(False)
plugin.worker_message({'type': 'result', 'id': 2})
assert not off_dir.exists() and plugin.active is None
plugin.disable_plugin()
print('PASS auto on/off, same-image refresh, queued latest, stale result discarded')
