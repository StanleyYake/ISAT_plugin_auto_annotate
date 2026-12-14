"""Exercise plugin dock visibility and cleanup in a real ISAT MainWindow."""
import os
import sys

from PyQt5 import QtCore, QtWidgets
from ISAT.widgets import mainwindow as mw

mw.CheckLatestVersionThread.start = lambda self: None
app = QtWidgets.QApplication([])
main = mw.MainWindow()
main.show()
app.processEvents()

def candidate():
    return next(p for p in main.plugin_manager.plugins if p.get_plugin_name() == 'Sam3LoraBatteryPlugin')

def checkbox(p):
    index = main.plugin_manager.plugins.index(p)
    return main.plugin_manager_dialog.tableWidget.cellWidget(index, 0)

def visible_unregistered():
    return [d for d in main.findChildren(QtWidgets.QDockWidget)
            if d.windowTitle() == 'SAM3 LoRA 文本辅助标注'
            and d.isVisible() and main.dockWidgetArea(d) == QtCore.Qt.NoDockWidgetArea]

p = candidate()
assert not p.enabled and not p.dock.isVisible(), 'disabled dock visible at startup'
assert not visible_unregistered()
check = checkbox(p)
check.setChecked(True)
app.processEvents()
assert p.enabled and p.dock.isVisible() and check.isChecked()
assert main.dockWidgetArea(p.dock) == QtCore.Qt.RightDockWidgetArea
p.dock.close()
app.processEvents()
assert not p.enabled and not p.dock.isVisible() and not check.isChecked(), 'close button state mismatch'
assert main.dockWidgetArea(p.dock) == QtCore.Qt.NoDockWidgetArea
check.setChecked(True)
app.processEvents()
assert p.enabled and p.dock.isVisible(), 're-enable failed'
check.setChecked(False)
app.processEvents()
assert not p.enabled and not p.dock.isVisible(), 'disable failed'
check.setChecked(True)
app.processEvents()
main.plugin_manager_dialog.reload_plugins()
app.processEvents()
assert not p.enabled and not p.dock.isVisible(), 'reloading kept old dock visible'
assert not visible_unregistered()
p2 = candidate()
assert p2 is not p and not p2.enabled and not p2.dock.isVisible()
main.plugin_manager_dialog.reload_plugins()
app.processEvents()
assert not visible_unregistered() and not candidate().dock.isVisible()
print('PASS startup hidden; enable; close checkbox sync; re-enable; disable; reload twice', flush=True)
sys.stdout.flush()
os._exit(0)
