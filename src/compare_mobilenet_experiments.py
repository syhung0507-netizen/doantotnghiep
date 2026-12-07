"""Write a round-2 comparison from saved predictions; never run inference/training."""

import argparse
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round1',required=True,type=Path)
    parser.add_argument('--round2',required=True,type=Path)
    args=parser.parse_args()
    old_dir,new_dir=args.round1.resolve(),args.round2.resolve()
    old,new=read_json(old_dir/'metrics.json'),read_json(new_dir/'metrics.json')
    old_run,new_run=read_json(old_dir/'run_config.json'),read_json(new_dir/'run_config.json')
    data=Path(new_run['data'])
    summary=read_json(data/'dataset_summary.json')
    previous_predictions=read_csv(old_dir/'test_predictions.csv')
    current_predictions=read_csv(new_dir/'test_predictions.csv')
    identity=lambda rows:{(r['sample_id'],r['true_label']) for r in rows}
    if identity(previous_predictions)!=identity(current_predictions):
        raise ValueError('The two Test sets differ; cannot claim same-Test comparison.')
    test_pixels=lambda directory:{(r['sample_id'],r['label'],r['prepared_sha256'])
        for r in read_csv(directory/'manifests/test.csv')}
    if test_pixels(Path(old_run['data']))!=test_pixels(data):
        raise ValueError('Test prepared image pixels or labels differ between rounds.')
    method_keys=('model','pretrained_weights','optimizer','feature_lr','classifier_lr',
                 'weight_decay','augmentation_train_only','validation_test_augmentation','normalization')
    if any(old_run[key]!=new_run[key] for key in method_keys):
        raise ValueError('Training method differs between rounds; review before presenting comparison.')
    count=len(current_predictions)
    comparison=dict(round1=str(old_dir),round2=str(new_dir),same_test_samples_and_labels=True,
        same_test_prepared_pixels=True,same_training_method=True,
        test_sample_count=count,class_counts=summary['class_counts'],split_class_counts=summary['split_class_counts'],
        excluded_count=summary['total_excluded'],
        accuracy_delta_pp=(new['test']['accuracy']-old['test']['accuracy'])*100,
        macro_f1_delta_pp=(new['test']['macro_f1']-old['test']['macro_f1'])*100,
        classes={})
    for label in ('OK','BRIDGE'):
        comparison['classes'][label]=dict(round1=old['test']['per_class'][label],round2=new['test']['per_class'][label],
            delta_pp={key:(new['test']['per_class'][label][key]-old['test']['per_class'][label][key])*100 for key in ('precision','recall','f1')},
            round2_one_vs_rest_accuracy=new['test']['accuracy'])
    p=lambda value:f'{value*100:.2f}%'
    lines=['# DIỄN GIẢI KẾT QUẢ — MobileNetV3-Small lần 2','',
        '## Dữ liệu và cách chia','',
        f'Gộp theo nhãn đã xác nhận: **{summary["class_counts"]["OK"]} OK**, **{summary["class_counts"]["BRIDGE"]} BRIDGE**. '
        f'Loại khỏi dataset xuất {summary["total_excluded"]} mẫu UNCERTAIN/chưa gán nhãn; không sửa hoặc xóa file gốc.','',
        '| Tập | OK | BRIDGE | Tổng |','|---|---:|---:|---:|']
    for split,counts in summary['split_class_counts'].items():
        lines.append(f'| {split} | {counts["OK"]} | {counts["BRIDGE"]} | {sum(counts.values())} |')
    lines+=['','Giữ nguyên ảnh nguồn Validation/Test của lần 1; bốn ảnh nguồn mới chỉ thêm vào Train. '
        'Mọi crop cùng ảnh nguồn ở cùng tập. Hai lần chạy có đúng cùng 43 mẫu Test và nhãn. '
        'Tỷ lệ hiện tại không còn 70/15/15 vì giữ nguyên holdout để so sánh.','',
        '## Thiết lập','',
        f'Seed {new_run["arguments"]["seed"]}; pretrained ImageNet khởi tạo mới (không resume checkpoint lần 1); '
        'RGB 224×224 letterbox và chuẩn hóa như lần 1. MobileNetV3-Small hai đầu ra OK=0, BRIDGE=1; '
        'AdamW backbone lr=1e-5, classifier lr=1e-3, weight decay=1e-3.','',
        f'Class weights chỉ từ Train: {new_run["class_weights"]}. '
        'Augmentation chỉ Train: lật ngang p=0,5 và brightness/contrast ±15%. Validation/Test không augmentation.','',
        f'Đã chạy {new["epochs_completed"]} epoch, best checkpoint ở **epoch {new["best_epoch"]}**. '
        'Early Stopping patience 8, tối đa 30 epoch. Chọn theo macro F1 Validation, hòa thì chọn loss thấp hơn. '
        'Không tinh chỉnh ngưỡng theo Test.','',
        '## Kết quả Test lần 2','',
        f'**Accuracy: {p(new["test"]["accuracy"])}; Macro F1: {new["test"]["macro_f1"]:.4f}.**','',
        '| Lớp | Precision | Recall | F1 | Support | Accuracy one-vs-rest |','|---|---:|---:|---:|---:|---:|']
    for label,metrics in new['test']['per_class'].items():
        lines.append(f'| {label} | {p(metrics["precision"])} | {p(metrics["recall"])} | {metrics["f1"]:.4f} | {metrics["support"]} | {p(new["test"]["accuracy"])} |')
    lines+=['','Accuracy là chỉ số chung. Với bài toán hai lớp, accuracy one-vs-rest của mỗi lớp '
        'cùng bằng accuracy chung; Recall thể hiện tỷ lệ nhận đúng trong từng lớp.','',
        'Confusion Matrix: hàng là nhãn thật, cột là dự đoán.','',
        '| Nhãn thật / Dự đoán | OK | BRIDGE |','|---|---:|---:|']
    for label,row in zip(('OK','BRIDGE'),new['test']['confusion_matrix']):
        lines.append(f'| {label} | {row[0]} | {row[1]} |')
    lines+=['','## So sánh trên cùng Test','',
        '| Chỉ số | Lần 1 | Lần 2 | Thay đổi (điểm %) |','|---|---:|---:|---:|',
        f'| Accuracy | {p(old["test"]["accuracy"])} | {p(new["test"]["accuracy"])} | {comparison["accuracy_delta_pp"]:+.2f} |',
        f'| Macro F1 | {p(old["test"]["macro_f1"])} | {p(new["test"]["macro_f1"])} | {comparison["macro_f1_delta_pp"]:+.2f} |']
    for label in ('OK','BRIDGE'):
        for key in ('precision','recall','f1'):
            a=old['test']['per_class'][label][key];b=new['test']['per_class'][label][key]
            lines.append(f'| {label} {key} | {p(a)} | {p(b)} | {(b-a)*100:+.2f} |')
    missed=[r['sample_id'] for r in current_predictions if r['true_label']=='BRIDGE' and r['predicted_label']=='OK']
    false_alarm=[r['sample_id'] for r in current_predictions if r['true_label']=='OK' and r['predicted_label']=='BRIDGE']
    lines+=['',f'BRIDGE bỏ sót: {len(missed)}/5. OK báo nhầm thành BRIDGE: {len(false_alarm)}/38.',
        '',f'Mẫu BRIDGE bỏ sót: {", ".join(missed) or "không có"}.',
        '',f'Mẫu OK báo nhầm: {", ".join(false_alarm) or "không có"}.','',
        '## Overfitting và giới hạn','',
        f'Best-model clean Train: accuracy {p(new["best_clean_train"]["accuracy"])}, '
        f'macro F1 {new["best_clean_train"]["macro_f1"]:.4f}. '
        f'Validation: accuracy {p(new["best_validation"]["accuracy"])}, macro F1 {new["best_validation"]["macro_f1"]:.4f}.','']
    if new['overfitting']['signs_detected']:
        lines+=['Có dấu hiệu overfitting theo kiểm tra tự động:',*['- '+sign for sign in new['overfitting']['signs']]]
    else:
        lines+=['Không thấy dấu hiệu mạnh theo tiêu chí khoảng cách/loss đang dùng; điều này không chứng minh mô hình không overfit.']
    lines+=['','Test chỉ có 5 BRIDGE; một mẫu đúng/sai thay đổi Recall 20 điểm %. '
        'Chưa có mã PCB hoặc cầu hàn vật lý: ảnh nguồn khác nhau có thể chụp cùng một lỗi. '
        'Cùng Test đã được xem ở lần 1, nên đây là so sánh thăm dò, không thay thế Test độc lập mới.','',
        'Không tự đổi nhãn hoặc gán nhãn mới để cải thiện kết quả. Không dùng Test để chọn checkpoint hoặc ngưỡng.','',
        '## File kết quả','',
        '- `best_model.pt`: checkpoint tốt nhất.',
        '- `history.csv/json`, `learning_curves.png`: loss/accuracy qua từng epoch.',
        '- `metrics.json`, `test_predictions.csv`, `test_confusion_matrix.csv/png`: đánh giá.',
        '- `comparison_round1.json`: so sánh lần 1/lần 2.',
        f'- Dataset: `{data}`.','',
        'Ảnh, nhãn và kết quả lần 1 được giữ nguyên; không sửa GUI, camera hoặc chương trình kiểm tra.','']
    with (new_dir/'comparison_round1.json').open('x',encoding='utf-8') as stream:
        json.dump(comparison,stream,ensure_ascii=False,indent=2)
    with (new_dir/'DIEN_GIAI_KET_QUA.md').open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(comparison,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
