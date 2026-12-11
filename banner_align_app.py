"""Banner Aligner - โปรแกรมหน้าต่างจัดภาพ still ให้ตรงกับ Banner (PySide6)
ต้องมี banner_align.py อยู่โฟลเดอร์เดียวกัน
pip install PySide6 opencv-python numpy
"""
import os, sys
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QBrush, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
                               QHBoxLayout, QVBoxLayout, QGroupBox, QCheckBox, QDoubleSpinBox,
                               QComboBox, QPlainTextEdit, QMessageBox,
                               QDialog, QRadioButton, QSpinBox, QScrollArea)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import banner_align as ba

TXT = {
    "th": dict(title="Banner Aligner - จัดภาพให้ตรง Banner", still="ภาพหลัก (still)", banner="Banner",
               result="ผลลัพธ์", drop="ลากไฟล์มาวางที่นี่\nหรือกดปุ่มเลือกไฟล์", pick_still="เลือก still…",
               pick_banner="เลือก Banner…", opts="ตัวเลือก", scale="ขยายผลลัพธ์ (เท่าของ Banner)",
               refine="ปรับละเอียด (ECC)", rigid="ไม่บิดภาพ (หมุน+เลื่อนเท่านั้น)", comp="วางข้อความ/กรอบของ Banner ทับ (ทดลอง)",
               run="จัดภาพ", save="บันทึก PNG…", bg="พื้นหลังตัวอย่าง", lang="ภาษา",
               need="กรุณาเลือกทั้งภาพ still และ Banner", ok="เสร็จแล้ว", err="เกิดข้อผิดพลาด",
               dark="เทา", white="ขาว", check="สลับดูทับ Banner",
               erase="ลบข้อความ…", m_fill="เติมด้วยภาพ (แดง)", m_clear="ทำให้โปร่งใส (ฟ้า)", m_undo="ยางลบ mask",
               brush="ขนาดแปรง", reset="ล้าง", mload="เปิด mask…", msave="บันทึก mask…", okbtn="ตกลง",
               undo="ย้อนกลับ (Ctrl+Z)", redo="ทำซ้ำ (Ctrl+Y)", zoom="ซูม (Ctrl+ลูกกลิ้ง)", fit="พอดีหน้าต่าง"),
    "en": dict(title="Banner Aligner - match still to banner", still="Main image (still)", banner="Banner",
               result="Result", drop="Drop a file here\nor use the button", pick_still="Choose still…",
               pick_banner="Choose banner…", opts="Options", scale="Output scale (x banner size)",
               refine="Fine refine (ECC)", rigid="No shear (rotate+shift only)", comp="Overlay banner text/frame (experimental)",
               run="Align", save="Save PNG…", bg="Preview background", lang="Language",
               need="Please choose both the still and the banner", ok="Done", err="Error",
               dark="Grey", white="White", check="Overlay on banner",
               erase="Erase text…", m_fill="Fill from still (red)", m_clear="Make transparent (blue)", m_undo="Unpaint",
               brush="Brush size", reset="Clear", mload="Load mask…", msave="Save mask…", okbtn="OK",
               undo="Undo (Ctrl+Z)", redo="Redo (Ctrl+Y)", zoom="Zoom (Ctrl+Wheel)", fit="Fit"),
}


def to_pix(bgra, size=360, bg=None):
    a = bgra
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGRA)
    elif a.shape[2] == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2BGRA)
    if bg is not None:
        al = a[..., 3:].astype(np.float32) / 255
        chk = np.zeros(a.shape[:2] + (3,), np.float32)
        chk[:] = bg
        rgb = a[..., :3] * al + chk * (1 - al)
        a = np.dstack([rgb.astype(np.uint8), np.full(a.shape[:2], 255, np.uint8)])
    a = np.ascontiguousarray(cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA))
    h, w = a.shape[:2]
    img = QImage(a.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(img).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class DropLabel(QLabel):
    changed = Signal(str)

    def __init__(self, text):
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 260)
        self.setAcceptDrops(True)
        self.setStyleSheet("QLabel{border:2px dashed #888;background:#2b2b2b;color:#ddd;}")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                self.changed.emit(p)
                break


class Worker(QThread):
    done = Signal(object)
    fail = Signal(str)

    def __init__(self, still, banner, **kw):
        super().__init__()
        self.still, self.banner, self.kw = still, banner, kw

    def run(self):
        try:
            self.done.emit(ba.align(self.still, self.banner, **self.kw))
        except Exception as e:
            self.fail.emit(str(e))


class Canvas(QLabel):
    """ภาพ banner ระบายด้วยเมาส์เพื่อสร้าง mask (รองรับ zoom + undo/redo)"""
    wheelZoom = Signal(int, float, float)
    MAXUNDO = 100

    def __init__(self, banner, mask):
        super().__init__()
        self.banner, self.mask = banner, mask
        self.value, self.radius, self.last = 255, 4, None
        self.undo_stack, self.redo_stack = [], []
        self.Z = 3.0
        self.set_zoom(3.0)

    def set_zoom(self, z):
        self.Z = max(1.0, min(24.0, z))
        h, w = self.banner.shape[:2]
        self.setFixedSize(int(w * self.Z), int(h * self.Z))
        self.redraw()

    def redraw(self):
        h, w = self.banner.shape[:2]
        al = self.banner[..., 3:] / 255.0
        v = self.banner[..., :3] * al + 60 * (1 - al)
        for val, col in ((255, (0, 0, 255)), (128, (255, 160, 0))):
            sel = self.mask == val
            v[sel] = v[sel] * 0.4 + np.array(col) * 0.6
        W, H = int(w * self.Z), int(h * self.Z)
        v = cv2.resize(v.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        self.setPixmap(to_pix(v, max(W, H)))

    # ---- undo / redo ----
    def push_undo(self):
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > self.MAXUNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.mask.copy())
            self.mask[:] = self.undo_stack.pop()
            self.redraw()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.mask.copy())
            self.mask[:] = self.redo_stack.pop()
            self.redraw()

    # ---- mouse ----
    def paint_to(self, e):
        p = (int(e.position().x() / self.Z), int(e.position().y() / self.Z))
        cv2.line(self.mask, self.last or p, p, self.value, self.radius * 2)
        self.last = p
        self.redraw()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        self.push_undo()  # 1 ครั้งที่ลากเมาส์ = 1 ขั้นของ Ctrl+Z
        self.last = None
        self.paint_to(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.paint_to(e)

    def mouseReleaseEvent(self, e):
        self.last = None

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:  # Ctrl + ลูกกลิ้ง = zoom
            dy = e.angleDelta().y()
            if dy:
                self.wheelZoom.emit(1 if dy > 0 else -1, e.position().x(), e.position().y())
            e.accept()
        else:
            e.ignore()


class MaskEditor(QDialog):
    def __init__(self, parent, banner, mask, t):
        super().__init__(parent)
        self.setWindowTitle(t["erase"])
        self.canvas = Canvas(banner, mask.copy())
        self.canvas.wheelZoom.connect(self.zoom_by)
        root = QVBoxLayout(self)
        bar = QHBoxLayout(); root.addLayout(bar)
        for i, (key, val) in enumerate((("m_fill", 255), ("m_clear", 128), ("m_undo", 0))):
            r = QRadioButton(t[key]); r.setChecked(i == 0)
            r.toggled.connect(lambda on, v=val: on and setattr(self.canvas, "value", v))
            bar.addWidget(r)
        bar.addWidget(QLabel(t["brush"]))
        sp = QSpinBox(); sp.setRange(1, 30); sp.setValue(4)
        sp.valueChanged.connect(lambda v: setattr(self.canvas, "radius", v))
        bar.addWidget(sp); bar.addStretch(1)

        bar2 = QHBoxLayout(); root.addLayout(bar2)
        for text, fn in ((t["undo"], self.canvas.undo), (t["redo"], self.canvas.redo)):
            b = QPushButton(text); b.clicked.connect(fn); bar2.addWidget(b)
        bar2.addSpacing(20)
        bar2.addWidget(QLabel(t["zoom"]))
        for text, fn in (("−", lambda: self.zoom_by(-1)), ("+", lambda: self.zoom_by(1))):
            b = QPushButton(text); b.setFixedWidth(32); b.clicked.connect(fn); bar2.addWidget(b)
        b = QPushButton(t["fit"]); b.clicked.connect(self.fit); bar2.addWidget(b)
        self.zl = QLabel(); self.zl.setMinimumWidth(50); bar2.addWidget(self.zl)
        bar2.addStretch(1)

        self.area = QScrollArea(); self.area.setWidget(self.canvas); root.addWidget(self.area, 1)
        bt = QHBoxLayout(); root.addLayout(bt)
        for key, fn in (("reset", self.reset), ("mload", self.load_mask), ("msave", self.save_mask), ("okbtn", self.accept)):
            b = QPushButton(t[key]); b.clicked.connect(fn); bt.addWidget(b)

        # คีย์ลัด
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.canvas.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.canvas.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=self.canvas.redo)
        QShortcut(QKeySequence("Ctrl+="), self, activated=lambda: self.zoom_by(1))
        QShortcut(QKeySequence("Ctrl++"), self, activated=lambda: self.zoom_by(1))
        QShortcut(QKeySequence("Ctrl+-"), self, activated=lambda: self.zoom_by(-1))
        QShortcut(QKeySequence("Ctrl+0"), self, activated=self.fit)
        self.resize(820, 760)
        self.update_zl()

    def update_zl(self):
        self.zl.setText(f"{self.canvas.Z:.1f}x")

    def zoom_to(self, z, cx=None, cy=None):
        """zoom โดยคงจุด (cx, cy) (พิกัดบน canvas) ไว้ใต้เมาส์/กลางจอ"""
        c = self.canvas
        hb, vb = self.area.horizontalScrollBar(), self.area.verticalScrollBar()
        vp = self.area.viewport()
        if cx is None:
            cx, cy = hb.value() + vp.width() / 2, vb.value() + vp.height() / 2
        old = c.Z
        ox, oy = cx - hb.value(), cy - vb.value()
        c.set_zoom(z)
        r = c.Z / old
        hb.setValue(int(cx * r - ox)); vb.setValue(int(cy * r - oy))
        self.update_zl()

    def zoom_by(self, steps, cx=None, cy=None):
        self.zoom_to(self.canvas.Z * 1.25 ** steps, cx, cy)

    def fit(self):
        h, w = self.canvas.banner.shape[:2]
        vp = self.area.viewport()
        self.zoom_to(min((vp.width() - 4) / w, (vp.height() - 4) / h))

    def reset(self):
        self.canvas.push_undo()
        self.canvas.mask[:] = 0; self.canvas.redraw()

    def load_mask(self):
        p, _ = QFileDialog.getOpenFileName(self, "", "", "PNG (*.png)")
        if not p: return
        m = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == self.canvas.mask.shape:
            self.canvas.push_undo()
            self.canvas.mask[:] = np.where(m > 192, 255, np.where(m > 64, 128, 0)); self.canvas.redraw()
        else:
            QMessageBox.warning(self, "", "mask ไม่ตรงขนาดกับ Banner / size mismatch")

    def save_mask(self):
        p, _ = QFileDialog.getSaveFileName(self, "", "mask.png", "PNG (*.png)")
        if p: cv2.imencode(".png", self.canvas.mask)[1].tofile(p)


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.lang = "th"
        self.still = self.banner = self.result = None
        self.still_path = self.banner_path = ""
        self.worker = None
        self.mask = None
        self._build()
        self.retext()
        self.resize(1200, 640)

    def _build(self):
        c = QWidget(); self.setCentralWidget(c)
        root = QVBoxLayout(c)
        top = QHBoxLayout(); root.addLayout(top, 1)
        self.g_still, self.g_banner, self.g_res = QGroupBox(), QGroupBox(), QGroupBox()
        self.l_still, self.l_banner = DropLabel(""), DropLabel("")
        self.l_res = QLabel(); self.l_res.setAlignment(Qt.AlignCenter); self.l_res.setMinimumSize(360, 260)
        self.l_res.setStyleSheet("QLabel{background:#2b2b2b;color:#ddd;}")
        self.b_still, self.b_banner = QPushButton(), QPushButton()
        self.l_still.changed.connect(lambda p: self.load("still", p))
        self.l_banner.changed.connect(lambda p: self.load("banner", p))
        self.b_still.clicked.connect(lambda: self.pick("still"))
        self.b_banner.clicked.connect(lambda: self.pick("banner"))
        for g, lab, btn in ((self.g_still, self.l_still, self.b_still), (self.g_banner, self.l_banner, self.b_banner)):
            v = QVBoxLayout(g); v.addWidget(lab, 1); v.addWidget(btn); top.addWidget(g, 1)
        v = QVBoxLayout(self.g_res); v.addWidget(self.l_res, 1)
        self.cb_view = QCheckBox(); self.cb_view.toggled.connect(self.show_result)
        hb = QHBoxLayout(); self.lb_bg = QLabel(); self.c_bg = QComboBox(); self.c_bg.currentIndexChanged.connect(self.show_result)
        hb.addWidget(self.lb_bg); hb.addWidget(self.c_bg, 1)
        v.addLayout(hb); v.addWidget(self.cb_view); top.addWidget(self.g_res, 1)

        self.g_opt = QGroupBox(); o = QHBoxLayout(self.g_opt)
        self.lb_scale = QLabel(); self.sp = QDoubleSpinBox(); self.sp.setRange(1, 8); self.sp.setSingleStep(1); self.sp.setValue(4)
        self.cb_ref = QCheckBox(); self.cb_ref.setChecked(True)
        self.cb_rigid = QCheckBox(); self.cb_comp = QCheckBox()
        self.b_erase = QPushButton(); self.b_erase.clicked.connect(self.edit_mask)
        for w in (self.lb_scale, self.sp, self.cb_ref, self.cb_rigid, self.cb_comp, self.b_erase):
            o.addWidget(w)
        o.addStretch(1)
        self.lb_lang = QLabel(); self.c_lang = QComboBox(); self.c_lang.addItems(["ไทย", "English"])
        self.c_lang.currentIndexChanged.connect(self.set_lang)
        o.addWidget(self.lb_lang); o.addWidget(self.c_lang)
        root.addWidget(self.g_opt)

        bt = QHBoxLayout()
        self.b_run, self.b_save = QPushButton(), QPushButton(); self.b_save.setEnabled(False)
        self.b_run.setMinimumHeight(36); self.b_run.clicked.connect(self.run)
        self.b_save.setMinimumHeight(36); self.b_save.clicked.connect(self.save)
        bt.addWidget(self.b_run, 2); bt.addWidget(self.b_save, 1); root.addLayout(bt)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(90); root.addWidget(self.log)

    def retext(self):
        t = TXT[self.lang]
        self.setWindowTitle(t["title"])
        self.g_still.setTitle(t["still"]); self.g_banner.setTitle(t["banner"]); self.g_res.setTitle(t["result"])
        for lab, im in ((self.l_still, self.still), (self.l_banner, self.banner)):
            if im is None: lab.setText(t["drop"])
        self.b_still.setText(t["pick_still"]); self.b_banner.setText(t["pick_banner"])
        self.g_opt.setTitle(t["opts"]); self.lb_scale.setText(t["scale"])
        self.cb_ref.setText(t["refine"]); self.cb_rigid.setText(t["rigid"]); self.cb_comp.setText(t["comp"])
        self.b_erase.setText(t["erase"]); self.b_run.setText(t["run"]); self.b_save.setText(t["save"]); self.lb_lang.setText(t["lang"])
        self.lb_bg.setText(t["bg"]); self.cb_view.setText(t["check"])
        i = self.c_bg.currentIndex()
        self.c_bg.blockSignals(True); self.c_bg.clear(); self.c_bg.addItems([t["dark"], t["white"]])
        self.c_bg.setCurrentIndex(max(i, 0)); self.c_bg.blockSignals(False)

    def set_lang(self, i):
        self.lang = "th" if i == 0 else "en"; self.retext()

    def pick(self, which):
        p, _ = QFileDialog.getOpenFileName(self, "", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if p: self.load(which, p)

    def load(self, which, path):
        try:
            im = ba.load(path)
        except Exception as e:
            QMessageBox.warning(self, TXT[self.lang]["err"], str(e)); return
        lab = self.l_still if which == "still" else self.l_banner
        if which == "still": self.still, self.still_path = im, path
        else:
            self.banner, self.banner_path = im, path
            self.mask = np.zeros(im.shape[:2], np.uint8)
        lab.setPixmap(to_pix(im, 340, (60, 60, 60))); lab.setToolTip(path)

    def edit_mask(self):
        t = TXT[self.lang]
        if self.banner is None:
            QMessageBox.information(self, t["title"], t["need"]); return
        d = MaskEditor(self, self.banner, self.mask, t)
        if d.exec():
            self.mask = d.canvas.mask

    def run(self):
        t = TXT[self.lang]
        if self.still is None or self.banner is None:
            QMessageBox.information(self, t["title"], t["need"]); return
        self.b_run.setEnabled(False); self.log.appendPlainText("…")
        self.worker = Worker(self.still, self.banner, scale=self.sp.value(), refine=self.cb_ref.isChecked(),
                             affine=not self.cb_rigid.isChecked(), composite=self.cb_comp.isChecked(), erase=self.mask.copy())
        self.worker.done.connect(self.on_done); self.worker.fail.connect(self.on_fail)
        self.worker.start()

    def on_done(self, img):
        self.result = img; self.b_run.setEnabled(True); self.b_save.setEnabled(True)
        self.log.appendPlainText(TXT[self.lang]["ok"]); self.show_result()

    def on_fail(self, msg):
        self.b_run.setEnabled(True); self.log.appendPlainText(msg)
        QMessageBox.warning(self, TXT[self.lang]["err"], msg)

    def show_result(self, *_):
        if self.result is None: return
        bg = (60, 60, 60) if self.c_bg.currentIndex() == 0 else (255, 255, 255)
        img = self.result
        if self.cb_view.isChecked() and self.banner is not None:
            ban = cv2.resize(self.banner, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
            al = ban[..., 3:] / 255.0
            img = (ban * al + img * (1 - al)).astype(np.uint8)
            img[..., 3] = np.maximum(img[..., 3], self.result[..., 3])
        self.l_res.setPixmap(to_pix(img, 340, bg))

    def save(self):
        base = os.path.splitext(os.path.basename(self.banner_path))[0]
        p, _ = QFileDialog.getSaveFileName(self, "", f"aligned_{base}.png", "PNG (*.png)")
        if p:
            cv2.imwrite(p, self.result); self.log.appendPlainText(p)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Main(); w.show()
    sys.exit(app.exec())
