"""Review the 52 saved GroupKFold false negatives in a separate PyQt window."""

import csv
import io
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


ROOT = Path(__file__).resolve().parents[2]
BRANCH = ROOT / "results/pcb_insufficient_solder_new_board_v1"
RUN = BRANCH / "group_kfold_3pcb_20261124_164226_706063_2cf29e52"
DIAGNOSTICS = "miss_diagnostics_20261124_171145"
INPUT = RUN / DIAGNOSTICS / "false_negative_samples.csv"
OUTPUT = BRANCH / "manual_false_negative_reviews" / DIAGNOSTICS / "review.csv"
PRIORITY_ROIS = {"ROI_029": 0, "ROI_022": 1}
DECISIONS = {
    "LABEL_CORRECT": "Xác nhận nhãn đúng",
    "CONFIRMED_INSUFFICIENT_SOLDER": "Xác nhận thực sự thiếu thiếc",
    "UNCERTAIN": "UNCERTAIN",
}
SOURCE_FIELDS = (
    "sample_id", "test_pcb", "roi_id", "source_path", "crop_path",
    "true_label", "predicted_label", "probability_ok",
    "probability_insufficient_solder",
)
FIELDS = (*SOURCE_FIELDS, "review_decision", "notes", "updated_at")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_samples():
    samples = read_csv(INPUT)
    if len(samples) != 52 or len({row["sample_id"] for row in samples}) != 52:
        raise ValueError("Danh sách phải có đúng 52 mã mẫu khác nhau.")
    for row in samples:
        sample_id = row["sample_id"]
        if (
            any(not row[field] for field in SOURCE_FIELDS)
            or row["test_pcb"] not in {"A", "B", "C"}
            or row["true_label"] != "INSUFFICIENT_SOLDER"
            or row["predicted_label"] != "OK"
        ):
            raise ValueError(f"Mẫu không khớp danh sách bỏ sót: {sample_id}")
        scores = [float(row[field]) for field in SOURCE_FIELDS[-2:]]
        if not all(0 <= p <= 1 for p in scores) or not math.isclose(sum(scores), 1, abs_tol=1e-5):
            raise ValueError(f"Xác suất không hợp lệ: {sample_id}")
        if not Path(row["crop_path"]).is_file():
            raise FileNotFoundError(f"Thiếu crop: {row['crop_path']}")
    return sorted(samples, key=lambda row: (
        row["test_pcb"] == "A",
        PRIORITY_ROIS.get(row["roi_id"], 2),
        float(row["probability_insufficient_solder"]),
        row["sample_id"],
    ))


class ReviewStore:
    def __init__(self, samples):
        self.samples = {row["sample_id"]: row for row in samples}
        self.entries = {}
        if OUTPUT.exists():
            for row in read_csv(OUTPUT):
                sample_id = row["sample_id"]
                original = self.samples.get(sample_id)
                if (
                    original is None or sample_id in self.entries
                    or any(row[field] != original[field] for field in SOURCE_FIELDS)
                    or row["review_decision"] not in ("", *DECISIONS)
                    or row["notes"] is None
                ):
                    raise ValueError(f"Dòng CSV duyệt không hợp lệ: {sample_id}")
                self.entries[sample_id] = row

    def save(self, sample_id, decision, notes):
        rows = self.entries.copy()
        rows[sample_id] = {
            **{key: self.samples[sample_id][key] for key in SOURCE_FIELDS},
            "review_decision": decision,
            "notes": notes,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in self.samples if key in rows)
        payload = buffer.getvalue().encode("utf-8-sig")
        target = QtCore.QSaveFile(str(OUTPUT))
        if not target.open(QtCore.QIODevice.WriteOnly):
            raise OSError(target.errorString())
        if target.write(payload) != len(payload):
            target.cancelWriting()
            raise OSError("Không ghi được đầy đủ CSV.")
        if not target.commit():
            raise OSError(target.errorString())
        self.entries = rows


class CropView(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.original = QtGui.QPixmap()
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setMinimumSize(260, 220)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background: #20242a; color: white")

    def show_crop(self, path):
        self.original = QtGui.QPixmap(str(path))
        self.fit_crop()
        return not self.original.isNull()

    def fit_crop(self):
        if self.original.isNull():
            self.setText("Không đọc được ảnh crop")
        else:
            self.setPixmap(self.original.scaled(
                self.contentsRect().size(), QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.FastTransformation,
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_crop()


class ReviewWindow(QtWidgets.QWidget):
    def __init__(self, samples, store):
        super().__init__()
        self.samples = samples
        self.store = store
        self.index = next((
            i for i, row in enumerate(samples)
            if not store.entries.get(row["sample_id"], {}).get("review_decision")
        ), 0)
        self.setWindowTitle("Duyệt mẫu thiếu thiếc bị bỏ sót")
        self.resize(910, 760)

        self.metadata = QtWidgets.QLabel()
        self.metadata.setTextFormat(QtCore.Qt.PlainText)
        self.crop = CropView()
        self.stats = QtWidgets.QLabel()
        self.status = QtWidgets.QLabel()
        self.notes = QtWidgets.QLineEdit()
        self.notes.setPlaceholderText("Nhập ghi chú, rồi nhấn Enter để lưu")
        self.notes.returnPressed.connect(self.save_notes)
        self.previous = QtWidgets.QPushButton("Ảnh trước (←)")
        self.following = QtWidgets.QPushButton("Ảnh tiếp (→)")
        self.previous.clicked.connect(lambda: self.move(-1))
        self.following.clicked.connect(lambda: self.move(1))
        self.save_button = QtWidgets.QPushButton("Lưu ghi chú")
        self.save_button.clicked.connect(self.save_notes)

        decisions = QtWidgets.QHBoxLayout()
        self.decision_buttons = []
        for number, (code, label) in enumerate(DECISIONS.items(), start=1):
            button = QtWidgets.QPushButton(f"{number}. {label}")
            button.clicked.connect(lambda checked=False, code=code: self.save_decision(code))
            decisions.addWidget(button)
            self.decision_buttons.append(button)
        navigation = QtWidgets.QHBoxLayout()
        for button in (self.previous, self.following, self.save_button):
            navigation.addWidget(button)
        for button in (self.previous, self.following, self.save_button, *self.decision_buttons):
            button.setFocusPolicy(QtCore.Qt.NoFocus)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.metadata)
        layout.addWidget(self.crop, 1)
        layout.addWidget(self.stats)
        layout.addLayout(decisions)
        layout.addWidget(self.notes)
        layout.addLayout(navigation)
        layout.addWidget(self.status)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.render_sample()

    @property
    def sample_id(self):
        return self.samples[self.index]["sample_id"]

    def render_sample(self):
        row = self.samples[self.index]
        pcb, roi = row["test_pcb"], row["roi_id"]
        self.metadata.setText(
            f"{self.index + 1}/{len(self.samples)}   |   PCB {pcb}   |   {roi}\n"
            f"Ảnh nguồn: {Path(row['source_path']).name}\n"
            f"Nhãn hiện tại: {row['true_label']}   |   Dự đoán: {row['predicted_label']}\n"
            f"P(OK) = {float(row['probability_ok']):.6%}   |   "
            f"P(thiếu thiếc) = {float(row['probability_insufficient_solder']):.6%}"
        )
        self.crop_ok = self.crop.show_crop(row["crop_path"])
        for button in self.decision_buttons:
            button.setEnabled(self.crop_ok)
        entry = self.store.entries.get(self.sample_id, {})
        self.notes.setText(entry.get("notes", ""))
        self.previous.setEnabled(self.index > 0)
        self.following.setEnabled(self.index + 1 < len(self.samples))
        self.update_progress()

    def update_progress(self):
        counts = Counter(row["review_decision"] for row in self.store.entries.values())
        reviewed = sum(counts[code] for code in DECISIONS)
        self.stats.setText(
            f"Đã duyệt {reviewed}/{len(self.samples)}   |   Còn {len(self.samples) - reviewed}\n"
            f"Nhãn đúng {counts['LABEL_CORRECT']}   |   "
            f"Xác nhận thiếu thiếc {counts['CONFIRMED_INSUFFICIENT_SOLDER']}   |   "
            f"UNCERTAIN {counts['UNCERTAIN']}"
        )
        current = self.store.entries.get(self.sample_id, {}).get("review_decision", "")
        suffix = "" if self.crop_ok else "   |   Không đọc được crop"
        self.status.setText(f"Mẫu hiện tại: {DECISIONS.get(current, 'Chưa duyệt')}{suffix}")

    def persist(self, decision=None):
        previous = self.store.entries.get(self.sample_id, {})
        current = previous.get("review_decision", "")
        decision = current if decision is None else decision
        notes = self.notes.text()
        if (decision, notes) == (current, previous.get("notes", "")):
            return True
        try:
            self.store.save(self.sample_id, decision, notes)
        except OSError as error:
            QtWidgets.QMessageBox.critical(self, "Lưu thất bại", str(error))
            return False
        self.update_progress()
        return True

    def save_notes(self):
        if self.persist():
            self.setFocus()

    def save_decision(self, code):
        if self.crop_ok and self.persist(code):
            self.setFocus()

    def move(self, offset):
        target = self.index + offset
        if 0 <= target < len(self.samples) and self.persist():
            self.index = target
            self.render_sample()
            self.setFocus()

    def keyPressEvent(self, event):
        actions = {
            QtCore.Qt.Key_Left: lambda: self.move(-1),
            QtCore.Qt.Key_Right: lambda: self.move(1),
            QtCore.Qt.Key_1: lambda: self.save_decision("LABEL_CORRECT"),
            QtCore.Qt.Key_2: lambda: self.save_decision("CONFIRMED_INSUFFICIENT_SOLDER"),
            QtCore.Qt.Key_3: lambda: self.save_decision("UNCERTAIN"),
        }
        action = actions.get(event.key())
        if action is not None and not self.notes.hasFocus():
            action()
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.persist():
            event.accept()
        else:
            event.ignore()


def main():
    app = QtWidgets.QApplication(sys.argv)
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    if font_path.is_file():
        font_id = QtGui.QFontDatabase.addApplicationFont(str(font_path))
        families = QtGui.QFontDatabase.applicationFontFamilies(font_id)
        if families:
            app.setFont(QtGui.QFont(families[0], 10))
    try:
        samples = load_samples()
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        lock = QtCore.QLockFile(str(OUTPUT.with_suffix(".lock")))
        lock.setStaleLockTime(0)
        if not lock.tryLock():
            raise OSError(f"Không thể khóa CSV để ghi. Kiểm tra phiên duyệt đang mở.\n{OUTPUT}")
        try:
            window = ReviewWindow(samples, ReviewStore(samples))
            window.show()
            window.setFocus()
            return app.exec_()
        finally:
            lock.unlock()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        QtWidgets.QMessageBox.critical(None, "Không mở được công cụ duyệt", str(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
