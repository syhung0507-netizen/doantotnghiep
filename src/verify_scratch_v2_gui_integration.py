"""Real algorithms/Qt saved-frame replay, plus real SDK device enumeration.

The replay uses a controlled camera buffer/encoder; it is NOT a hardware capture.
No model, algorithm, training source or original camera image is changed.
"""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import argparse
import ctypes
import hashlib
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PyQt5.QtCore import QThread,pyqtSignal,QTimer,Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont,QFontDatabase
import test_2 as ui
from evaluate_pcb_scratch_opencv import ROOT,save_json,sha
from pcb_scratch_v2_camera_inspection import REFERENCE_CASE,REFERENCE_RUN
from dataclasses import asdict

SOURCE=ROOT/'results/mobilenet_camera_inspection/20261110_175229_452784_f93dc182/PCB_20261110_175229_453858.bmp'
REPLAY_SOURCE=ROOT/'results/mobilenet_camera_inspection/20261110_175229_452784_f93dc182/PCB_20261110_175229_453858.bmp'
EXPERIMENT=REFERENCE_CASE


class DirectScratchWorker(QThread):
    done=pyqtSignal(object)
    def __init__(self,inspector,out):super().__init__();self.inspector=inspector;self.out=out
    def run(self):
        try:self.done.emit(self.inspector.inspect(SOURCE,self.out))
        except Exception as exc:self.done.emit(dict(error=str(exc)))


def wait_until(condition,seconds=240):
    end=time.monotonic()+seconds
    while not condition() and time.monotonic()<end:QTest.qWait(20)
    if not condition():raise RuntimeError('Qt verification timed out')


def prove_archived_v2(result,out):
    expected=json.loads((REFERENCE_CASE/'report.json').read_text(encoding='utf-8'))
    actual=result['report']
    assert actual['algorithm']=='scratch_V2' and actual['candidate_count']==expected['candidate_count']==7
    for a,b in zip(actual['detections'],expected['detections']):
        assert a['candidate_id']==b['candidate_id']
        np.testing.assert_allclose(a['polyline_original'],b['polyline_original'],rtol=0,atol=1e-6)
        np.testing.assert_allclose(a['polyline_canonical'],b['polyline_canonical'],rtol=0,atol=1e-6)
    image=Path(result['output_dir'])/'scratch_only_original.png'
    exact_png=sha(image)==sha(REFERENCE_CASE/'scratch_only_original.png')
    assert exact_png,'Original V2 magenta overlay pixels differ'
    import sys
    forbidden=['pcb_scratch_local_unknown_deformation','pcb_scratch_trace_continuity_unknown','pcb_scratch_camera_inspection']
    loaded=[name for name in forbidden if name in sys.modules]
    assert not loaded,loaded
    save_json(out/'v2_provenance_verification.json',dict(reference_case=str(REFERENCE_CASE),
        candidate_count=7,coordinates_match=True,magenta_png_sha256=sha(image),
        exact_png_bytes_match=True,forbidden_branches_loaded=loaded,
        original_v2_source_hashes=actual['algorithm_source_sha256']))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    out=args.output or ROOT/'results'/f'scratch_v2_gui_verification_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True,exist_ok=False);print('OUTPUT',out,flush=True)
    source_sha=sha(SOURCE)
    app=QApplication.instance() or QApplication([])
    # Windows' offscreen plugin may not discover system fonts automatically.
    # Test rendering only; production test_2.py keeps its existing font setup.
    font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf'
    if font_path.exists():
        font_id=QFontDatabase.addApplicationFont(str(font_path))
        families=QFontDatabase.applicationFontFamilies(font_id)
        if families:app.setFont(QFont(families[0],9))
    window=ui.MainWindow();window.show();errors=[];heartbeats=[]
    timer=QTimer();timer.timeout.connect(lambda:heartbeats.append(time.monotonic()));timer.start(30)
    direct=None
    try:
        wait_until(lambda:window._model_worker is None)
        if not window._model_ready:raise RuntimeError('Bridge initialization failed: '+str(window._model_error))
        inspector=window._inspector
        if inspector.scratch_inspector is None:raise RuntimeError('Scratch initialization failed: '+str(inspector.scratch_initialization_error))
        default=json.loads((REFERENCE_RUN/'configuration.json').read_text(encoding='utf-8'))['scratch_config']
        assert inspector.scratch_inspector.config.dictionary()==default
        device_list=ui.MV_CC_DEVICE_INFO_LIST()
        code=ui.MvCamera.MV_CC_EnumDevices(ui.MV_GIGE_DEVICE|ui.MV_USB_DEVICE,device_list)
        camera=dict(sdk_initialized=window.sdk_initialized,enumeration_return=code,device_count=int(device_list.nDeviceNum),
            hardware_capture_tested=False,reason='Saved-frame replay below is not a physical exposure; no camera was opened')
        save_json(out/'camera_probe.json',camera)
        print('CAMERA',json.dumps(camera),flush=True)
        received=[];count=len(heartbeats)
        direct=DirectScratchWorker(inspector.scratch_inspector,out/'direct_scratch')
        direct.done.connect(received.append);direct.start()
        wait_until(lambda:bool(received) and not direct.isRunning())
        result=received[0]
        if 'error' in result:raise RuntimeError(result['error'])
        assert result['report']['success'] and len(heartbeats)>count
        prove_archived_v2(result,out)
        direct_stats=dict(success=True,candidates=result['report']['candidate_count'],
            reference_id=result['report']['reference_id'],registration=result['report']['registration'],
            gui_heartbeat_ticks=len(heartbeats)-count,parameters_exactly_match_experiment=True)
        print('DIRECT_SCRATCH',json.dumps(direct_stats),flush=True)
        pixels=cv2.imread(str(REPLAY_SOURCE),0);height,width=pixels.shape
        raw=pixels.tobytes();buffer=ctypes.create_string_buffer(raw,len(raw))
        operation=SimpleNamespace(buf_lock=threading.Lock(),buf_save_image=buffer,obj_cam=object(),
            st_frame_info=SimpleNamespace(nWidth=width,nHeight=height,nFrameLen=len(raw),enPixelType=0x01080001,nFrameNum=456))
        window.camera_operation=operation;window.connected=True;window.grabbing=True;window.btn_capture.setEnabled(True)
        saved=[]
        def encode_snapshot(snapshot,folder):
            data=ctypes.string_at(snapshot.buf_save_image,snapshot.st_frame_info.nFrameLen)
            assert hashlib.sha256(data).digest()==hashlib.sha256(raw).digest()
            image=np.frombuffer(data,np.uint8).reshape(height,width)
            path=Path(folder)/'PCB_replay_click_snapshot.bmp'
            if not cv2.imwrite(str(path),image):raise RuntimeError('Replay encoding failed')
            saved.append(path);return path
        count=len(heartbeats)
        with patch.object(ui,'MOBILENET_OUTPUT_ROOT',out/'replay_capture'),patch.object(ui,'save_frame',side_effect=encode_snapshot),\
             patch.object(ui.QMessageBox,'critical',side_effect=lambda *a:errors.append(str(a[-1]))):
            QTest.mouseClick(window.btn_capture,Qt.LeftButton)
            assert not window.btn_capture.isEnabled()
            ctypes.memset(buffer,0,len(raw))
            window.capture_image()  # Duplicate click is ignored while busy.
            wait_until(lambda:window._inspection_worker is None)
        if errors:raise RuntimeError('Replay GUI error: '+'; '.join(errors))
        assert len(saved)==1 and window.btn_capture.isEnabled() and len(heartbeats)>count
        frame=saved[0];folder=frame.parent
        bridge=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        scratch=json.loads((folder/'scratch_v2/report.json').read_text(encoding='utf-8'))
        full=json.loads((folder/'full_inspection.json').read_text(encoding='utf-8'))
        assert bridge['success'] and bridge['executed_roi_count']==43
        assert sum(bridge['counts'].values())==43 and scratch['success']
        assert Path(bridge['source_path'])==Path(scratch['source_path'])==frame
        assert np.array_equal(cv2.imread(str(frame),0),pixels)
        assert full['snapshot']['pixel_bytes_sha256']==hashlib.sha256(raw).hexdigest()
        assert scratch['candidate_count']==len(scratch['candidates'])==7
        assert 'UNCONFIRMED' in window.result_text.text()
        assert window.result_image.pixmap() is not None and window.scratch_image.pixmap() is not None
        assert f'BRIDGE: {bridge["counts"]["BRIDGE"]}' in window.result_text.text()
        for row in scratch['candidates']:assert row['id']+':' in window.scratch_details.toPlainText()
        window.grab().save(str(out/'offline_replay_gui.png'))
        original_bridge=json.loads((REPLAY_SOURCE.parent/'report.json').read_text(encoding='utf-8'))
        assert bridge['counts']==original_bridge['counts']
        verification=dict(gui_initialization=True,camera=camera,separate_real_scratch=direct_stats,
            offline_replay=dict(bridge_counts=bridge['counts'],bridge_roi_count=43,
                bridge_counts_match_prior_camera_report=True,scratch_candidates=scratch['candidate_count'],
                same_saved_source=True,click_snapshot_preserved_after_live_buffer_mutation=True,
                single_capture_only=True,capture_unlocked_after_finish=True,gui_heartbeat_ticks=len(heartbeats)-count,
                source_file=str(frame),replayed_from=str(REPLAY_SOURCE),output_dir=str(folder),hardware=False),
            gui_summary=window.result_text.text(),errors=[],v2_reference_7_reproduced=True,original_source_unchanged=sha(SOURCE)==source_sha,
            checkpoint=inspector.predictor.metadata)
        save_json(out/'verification.json',verification)
        print(json.dumps(verification,ensure_ascii=True,indent=2),flush=True)
    finally:
        if direct is not None and direct.isRunning():direct.wait()
        wait_until(lambda:window._inspection_worker is None)
        timer.stop();window.camera_operation=None;window.grabbing=False;window.connected=False
        window.close();app.processEvents()


if __name__=='__main__':main()
