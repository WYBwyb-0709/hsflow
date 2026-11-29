# -*- coding: utf-8 -*-
"""跨平台 GUI 入口: python -m hsflow.gui_main

PySide6 (Qt6) 优先, 回退 PyQt6, 再回退 tkinter (仅基础功能)。
功能:
  - 多卡/CPU 选择
  - 配置编辑 / 加载 / 保存
  - 实时进度条 + 控制台日志
  - OpenGL 离屏预览 (集成到右侧图形区)
  - 导出 STL / PNG / 结果 npz
"""
import sys
import os
import json
import threading
import time
from pathlib import Path

# 优先尝试 PySide6
try:
    from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                                    QHBoxLayout, QFormLayout, QGridLayout,
                                    QGroupBox, QLabel, QLineEdit, QSpinBox,
                                    QDoubleSpinBox, QComboBox, QPushButton,
                                    QTextEdit, QProgressBar, QFileDialog,
                                    QMessageBox, QCheckBox, QSplitter, QTabWidget)
    from PySide6.QtCore import Qt, Signal, QObject, QTimer
    from PySide6.QtGui import QPixmap, QImage, QFont, QColor
    QT_API = "PySide6"
except ImportError:
    try:
        from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                                      QHBoxLayout, QFormLayout, QGridLayout,
                                      QGroupBox, QLabel, QLineEdit, QSpinBox,
                                      QDoubleSpinBox, QComboBox, QPushButton,
                                      QTextEdit, QProgressBar, QFileDialog,
                                      QMessageBox, QCheckBox, QSplitter, QTabWidget)
        from PyQt6.QtCore import Qt, pyqtSignal as Signal, QObject, QTimer
        from PyQt6.QtGui import QPixmap, QImage, QFont, QColor
        QT_API = "PyQt6"
    except ImportError:
        QT_API = "tkinter"

        # 无 Qt 环境下的占位定义, 保证模块可导入 (GUI 功能需安装 PySide6/PyQt6)
        class QObject(object):
            def __init__(self, *args, **kwargs):
                pass

        class QMainWindow(object):
            def __init__(self, *args, **kwargs):
                pass

        class Signal(object):
            def __init__(self, *args, **kwargs):
                pass

import numpy as np

from . import compat
from .device import probe_all, select_device
from .optimizer import HypersonicOptimizer, stop_optimization
from .geometry import export_advanced_stl, build_3d_vehicle
from .render import render_stl


class WorkerSignals(QObject):
    progress = Signal(int, str)
    log = Signal(str)
    finished = Signal(object, float)  # best_x, best_obj
    error = Signal(str)


class OptimizeWorker(threading.Thread):
    def __init__(self, cfg, signals):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.signals = signals

    def run(self):
        try:
            def cb(pct, msg):
                self.signals.progress.emit(int(pct), msg)
            self.cfg["callback"] = cb
            self.cfg["log_callback"] = lambda m: self.signals.log.emit(m)

            opt = HypersonicOptimizer(self.cfg)
            best_x, best_obj = opt.optimize()
            self.signals.finished.emit(best_x, best_obj)
        except Exception as e:
            self.signals.error.emit(str(e))
            import traceback
            traceback.print_exc()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("hsflow - 高超声速飞行器设计套件")
        self.resize(1200, 800)
        self._build_ui()
        self._refresh_devices()
        self.worker = None
        self.signals = WorkerSignals()
        self.signals.progress.connect(self._on_progress)
        self.signals.log.connect(self._on_log)
        self.signals.finished.connect(self._on_finished)
        self.signals.error.connect(self._on_error)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # 左侧: 配置面板
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        splitter.addWidget(left)

        # 设备选择
        dev_group = QGroupBox("计算设备")
        dev_layout = QFormLayout(dev_group)
        self.cmb_device = QComboBox()
        self.cmb_device.addItem("自动选择", "auto")
        dev_layout.addRow("设备:", self.cmb_device)
        self.chk_tf32 = QCheckBox("启用 TF32 (Ampere+)")
        self.chk_tf32.setChecked(True)
        dev_layout.addRow("", self.chk_tf32)
        self.chk_compile = QCheckBox("torch.compile 加速")
        dev_layout.addRow("", self.chk_compile)
        left_layout.addWidget(dev_group)

        # 流场参数
        flow_group = QGroupBox("流场条件")
        flow_layout = QFormLayout(flow_group)
        self.spin_ref = QDoubleSpinBox()
        self.spin_ref.setRange(0.01, 10.0)
        self.spin_ref.setValue(1.0)
        self.spin_ref.setSingleStep(0.1)
        flow_layout.addRow("参考长度:", self.spin_ref)

        self.spin_mach = QDoubleSpinBox()
        self.spin_mach.setRange(1.0, 25.0)
        self.spin_mach.setValue(6.0)
        self.spin_mach.setSingleStep(0.5)
        flow_layout.addRow("马赫数:", self.spin_mach)

        self.spin_alt = QDoubleSpinBox()
        self.spin_alt.setRange(0.0, 100000.0)
        self.spin_alt.setValue(30000.0)
        self.spin_alt.setSingleStep(1000.0)
        flow_layout.addRow("高度:", self.spin_alt)

        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(-10.0, 20.0)
        self.spin_alpha.setValue(3.0)
        self.spin_alpha.setSingleStep(0.5)
        flow_layout.addRow("攻角:", self.spin_alpha)

        self.cmb_grid = QComboBox()
        self.cmb_grid.addItems(["coarse", "medium", "fine", "ultra"])
        self.cmb_grid.setCurrentText("medium")
        flow_layout.addRow("网格精度:", self.cmb_grid)

        self.chk_realgas = QCheckBox("真实气体模型")
        self.chk_realgas.setChecked(True)
        flow_layout.addRow("", self.chk_realgas)

        self.chk_thermal = QCheckBox("热传导求解")
        self.chk_thermal.setChecked(True)
        flow_layout.addRow("", self.chk_thermal)

        self.cmb_tbc = QComboBox()
        self.cmb_tbc.addItems(["isothermal", "adiabatic"])
        flow_layout.addRow("壁面热边界:", self.cmb_tbc)

        self.spin_tw = QDoubleSpinBox()
        self.spin_tw.setRange(0.0, 5000.0)
        self.spin_tw.setValue(0.0)
        self.spin_tw.setSpecialValueText("自动(绝热壁/恢复温度)")
        flow_layout.addRow("壁温:", self.spin_tw)

        left_layout.addWidget(flow_group)

        # 几何参数
        geo_group = QGroupBox("几何参数 (LERX + 掠翼/翼展角)")
        geo_layout = QFormLayout(geo_group)
        self.spin_lerx_str = QDoubleSpinBox()
        self.spin_lerx_str.setRange(0.0, 0.3)
        self.spin_lerx_str.setValue(0.05)
        self.spin_lerx_str.setSingleStep(0.01)
        geo_layout.addRow("LERX 强度:", self.spin_lerx_str)

        self.spin_lerx_start = QDoubleSpinBox()
        self.spin_lerx_start.setRange(0.0, 0.5)
        self.spin_lerx_start.setValue(0.2)
        self.spin_lerx_start.setSingleStep(0.05)
        geo_layout.addRow("LERX 起始:", self.spin_lerx_start)

        self.spin_sweep = QDoubleSpinBox()
        self.spin_sweep.setRange(0.0, 80.0)
        self.spin_sweep.setValue(45.0)
        self.spin_sweep.setSingleStep(5.0)
        geo_layout.addRow("掠翼角:", self.spin_sweep)

        self.spin_dihedral = QDoubleSpinBox()
        self.spin_dihedral.setRange(-10.0, 10.0)
        self.spin_dihedral.setValue(0.0)
        self.spin_dihedral.setSingleStep(1.0)
        geo_layout.addRow("翼展角:", self.spin_dihedral)

        self.chk_shell = QCheckBox("含机壳参数 (加厚/曲率)")
        geo_layout.addRow("", self.chk_shell)

        left_layout.addWidget(geo_group)

        # 优化参数
        opt_group = QGroupBox("差分进化参数")
        opt_layout = QFormLayout(opt_group)
        self.spin_gen = QSpinBox()
        self.spin_gen.setRange(1, 500)
        self.spin_gen.setValue(40)
        opt_layout.addRow("最大代数:", self.spin_gen)

        self.spin_pop = QSpinBox()
        self.spin_pop.setRange(4, 64)
        self.spin_pop.setValue(12)
        opt_layout.addRow("种群大小:", self.spin_pop)

        left_layout.addWidget(opt_group)

        # I/O
        io_group = QGroupBox("输出")
        io_layout = QFormLayout(io_group)
        self.txt_stl = QLineEdit("output.stl")
        self.btn_stl = QPushButton("浏览...")
        self.btn_stl.clicked.connect(lambda: self._pick_file(self.txt_stl, "STL 文件 (*.stl)"))
        h = QHBoxLayout(); h.addWidget(self.txt_stl); h.addWidget(self.btn_stl)
        io_layout.addRow("STL:", h)

        self.txt_png = QLineEdit("output.png")
        self.btn_png = QPushButton("浏览...")
        self.btn_png.clicked.connect(lambda: self._pick_file(self.txt_png, "PNG 图片 (*.png)"))
        h = QHBoxLayout(); h.addWidget(self.txt_png); h.addWidget(self.btn_png)
        io_layout.addRow("预览图:", h)

        self.txt_res = QLineEdit("result.npz")
        self.btn_res = QPushButton("浏览...")
        self.btn_res.clicked.connect(lambda: self._pick_file(self.txt_res, "NPZ 结果 (*.npz)"))
        h = QHBoxLayout(); h.addWidget(self.txt_res); h.addWidget(self.btn_res)
        io_layout.addRow("结果:", h)

        self.btn_load = QPushButton("加载配置...")
        self.btn_load.clicked.connect(self._load_config)
        io_layout.addRow("", self.btn_load)

        self.btn_save = QPushButton("保存配置...")
        self.btn_save.clicked.connect(self._save_config)
        io_layout.addRow("", self.btn_save)

        left_layout.addWidget(io_group)

        # 控制按钮
        btn_layout = QHBoxLayout()
        self.btn_start = QPushButton("开始优化")
        self.btn_start.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_start.clicked.connect(self._start_optimize)
        btn_layout.addWidget(self.btn_start)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_optimize)
        btn_layout.addWidget(self.btn_stop)

        left_layout.addLayout(btn_layout)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        left_layout.addWidget(self.progress)

        left_layout.addStretch()

        # 右侧: 日志 + 预览
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        splitter.addWidget(right)

        self.tabs = QTabWidget()
        right_layout.addWidget(self.tabs)

        # 日志页
        self.log_widget = QTextEdit()
        self.log_widget.setReadOnly(True)
        self.log_widget.setFont(QFont("Consolas, Monospace", 9))
        self.tabs.addTab(self.log_widget, "控制台日志")

        # 预览页
        self.preview_label = QLabel("预览图将在优化完成后显示")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(400, 300)
        self.preview_label.setStyleSheet("border: 1px solid #888; background: #f0f0f0;")
        self.tabs.addTab(self.preview_label, "STL 预览")

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([400, 800])

    def _refresh_devices(self):
        info = probe_all()
        self.cmb_device.clear()
        self.cmb_device.addItem("自动选择 (推荐)", "auto")
        for i, gpu in enumerate(info["gpus"]):
            self.cmb_device.addItem("GPU %d: %s" % (i, gpu), "cuda:%d" % i)
        self.cmb_device.addItem("CPU", "cpu")

    def _pick_file(self, line_edit, filter_str):
        path, _ = QFileDialog.getSaveFileName(self, "选择文件", line_edit.text(), filter_str)
        if path:
            line_edit.setText(path)

    def _load_config(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载配置", "", "JSON (*.json)")
        if path:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self._apply_config(cfg)
            self.log_widget.append("已加载配置: %s" % path)

    def _save_config(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存配置", "", "JSON (*.json)")
        if path:
            cfg = self._collect_config()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
            self.log_widget.append("已保存配置: %s" % path)

    def _collect_config(self):
        return {
            "ref_length": self.spin_ref.value(),
            "Mach": self.spin_mach.value(),
            "altitude": self.spin_alt.value(),
            "alpha": self.spin_alpha.value(),
            "grid_level": self.cmb_grid.currentText(),
            "max_generations": self.spin_gen.value(),
            "popsize": self.spin_pop.value(),
            "enable_shell": self.chk_shell.isChecked(),
            "use_real_gas": self.chk_realgas.isChecked(),
            "use_thermal": self.chk_thermal.isChecked(),
            "thermal_bc_type": self.cmb_tbc.currentText(),
            "wall_temperature": None if self.spin_tw.value() == 0.0 else self.spin_tw.value(),
            "lerx_strength": self.spin_lerx_str.value(),
            "lerx_start": self.spin_lerx_start.value(),
            "sweep_deg": self.spin_sweep.value(),
            "dihedral_deg": self.spin_dihedral.value(),
            "device": self.cmb_device.currentData(),
            "checkpoint_dir": "./opt_checkpoints",
            "checkpoint_freq": 5,
            "output_stl": self.txt_stl.text(),
            "output_png": self.txt_png.text(),
            "render_width": 640,
            "render_height": 480,
        }

    def _apply_config(self, cfg):
        self.spin_ref.setValue(cfg.get("ref_length", 1.0))
        self.spin_mach.setValue(cfg.get("Mach", 6.0))
        self.spin_alt.setValue(cfg.get("altitude", 30000.0))
        self.spin_alpha.setValue(cfg.get("alpha", 3.0))
        self.cmb_grid.setCurrentText(cfg.get("grid_level", "medium"))
        self.spin_gen.setValue(cfg.get("max_generations", 40))
        self.spin_pop.setValue(cfg.get("popsize", 12))
        self.chk_shell.setChecked(cfg.get("enable_shell", False))
        self.chk_realgas.setChecked(cfg.get("use_real_gas", True))
        self.chk_thermal.setChecked(cfg.get("use_thermal", True))
        self.cmb_tbc.setCurrentText(cfg.get("thermal_bc_type", "isothermal"))
        tw = cfg.get("wall_temperature", None)
        self.spin_tw.setValue(0.0 if tw is None else tw)
        self.spin_lerx_str.setValue(cfg.get("lerx_strength", 0.05))
        self.spin_lerx_start.setValue(cfg.get("lerx_start", 0.2))
        self.spin_sweep.setValue(cfg.get("sweep_deg", 45.0))
        self.spin_dihedral.setValue(cfg.get("dihedral_deg", 0.0))
        self.txt_stl.setText(cfg.get("output_stl", "output.stl"))
        self.txt_png.setText(cfg.get("output_png", "output.png"))
        dev = cfg.get("device", "auto")
        idx = self.cmb_device.findData(dev)
        if idx >= 0:
            self.cmb_device.setCurrentIndex(idx)

    def _start_optimize(self):
        cfg = self._collect_config()
        os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)
        self.log_widget.clear()
        self.log_widget.append("=== 开始优化 ===")
        self.log_widget.append("设备: %s" % cfg["device"])
        self.worker = OptimizeWorker(cfg, self.signals)
        self.worker.start()

    def _stop_optimize(self):
        stop_optimization.set()
        self.log_widget.append("用户请求停止, 等待当前评估完成...")
        self.btn_stop.setEnabled(False)

    def _on_progress(self, pct, msg):
        self.progress.setValue(pct)
        if pct % 10 == 0 or pct == 100:
            self.log_widget.append("[%3d%%] %s" % (pct, msg))

    def _on_log(self, msg):
        self.log_widget.append(msg)
        self.log_widget.verticalScrollBar().setValue(
            self.log_widget.verticalScrollBar().maximum())

    def _on_finished(self, best_x, best_obj):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress.setValue(100)
        if best_x is not None:
            import numpy as np
            self.log_widget.append("\n=== 优化完成 ===")
            self.log_widget.append("最优 L/D = %.4f" % (-best_obj))
            self.log_widget.append("最优设计向量: %s" % np.round(best_x, 4))
            self._export_results(best_x, best_obj)
        else:
            self.log_widget.append("\n优化未收敛 (无有效结果)")

    def _on_error(self, err):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.log_widget.append("\n错误: %s" % err)
        QMessageBox.critical(self, "优化错误", err)

    def _export_results(self, best_x, best_obj):
        cfg = self._collect_config()
        # STL
        if self.txt_stl.text():
            try:
                export_advanced_stl(best_x, cfg, cfg["output_stl"],
                                     resolution=cfg["grid_level"])
                self.log_widget.append("STL 已导出: %s" % cfg["output_stl"])
            except Exception as e:
                self.log_widget.append("STL 导出失败: %s" % e)
        # 预览图
        if self.txt_png.text():
            try:
                lerx = [cfg["lerx_strength"], cfg["lerx_start"], best_x[10],
                        cfg["sweep_deg"], cfg["dihedral_deg"]]
                verts, faces = build_3d_vehicle(best_x, cfg, lerx,
                                                 resolution=cfg["grid_level"])
                img = render_stl(verts, faces, width=640, height=480)
                from PIL import Image
                Image.fromarray(img).save(cfg["output_png"])
                self.log_widget.append("预览图已导出: %s" % cfg["output_png"])
                # 显示预览
                qimg = QImage(img.data, img.shape[1], img.shape[0],
                              img.strides[0], QImage.Format_RGB888)
                pix = QPixmap.fromImage(qimg)
                self.preview_label.setPixmap(pix.scaled(
                    self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            except Exception as e:
                self.log_widget.append("预览图导出失败: %s" % e)
        # NPZ
        if self.txt_res.text():
            try:
                np.savez(cfg["output_stl"].replace(".stl", ".npz"), best_x=best_x, best_obj=best_obj)
                self.log_widget.append("结果已保存: %s" % self.txt_res.text())
            except Exception as e:
                self.log_widget.append("结果保存失败: %s" % e)


def main():
    compat.ensure_utf8_stdio()
    if QT_API not in ("PySide6", "PyQt6"):
        print("未检测到 PySide6/PyQt6, 请先安装: pip install PySide6")
        return
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()