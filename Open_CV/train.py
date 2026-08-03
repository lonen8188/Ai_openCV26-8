# pip install roboflow
# pip install -U ultralytics

# 로보플로우에 Download Dataset -> show download code -> Jupyter 코드 복사 붙이기
from roboflow import Roboflow

#
rf = Roboflow(api_key="제공된키")
project = rf.workspace("만들어진워크스페이스").project("내가만든프로젝트")
version = project.version(1)
dataset = version.download("yolov8")

# 1) 기존 CPU 전용 PyTorch 삭제
# pip uninstall torch torchvision torchaudio -y

# 2) GTX 1060용 CUDA 11.8 지원 PyTorch 설치
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
import os
import torch
from ultralytics import YOLO


def run_training():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 학습을 시작합니다. 사용 장치: {device}")

    # Roboflow에서 생성된 실제 폴더명으로 경로 설정
    yaml_path = os.path.abspath("./My-First-Project-1/data.yaml")

    print(f"📂 불러올 yaml 경로: {yaml_path}")

    if not os.path.exists(yaml_path):
        print(f"\n❌ 오류: '{yaml_path}' 위치에 data.yaml 파일이 없습니다!")
        print(
            "💡 C:\\Open_CV\\My-First-Project-1 폴더 안에 data.yaml이 존재하는지 확인해 주세요."
        )
        return

    # 전이 학습 모델 로드
    model = YOLO("yolov8n.pt")

    # 학습 시작
    results = model.train(
        data=yaml_path,  # 절대 경로로 지정된 yaml 파일 전달
        epochs=50,
        imgsz=640,
        batch=16,
        workers=0,  # Windows 환경 CPU 학습 안정화 설정
        device=device,
        project="my_runs",
        name="custom_yolo",
        exist_ok=True,
    )

    print("\n✅ 학습이 완료되었습니다!")
    print(
        "훈련된 모델 가중치: 'runs/detect/my_runs/custom_yolo/weights/best.pt'"
    )


if __name__ == "__main__":
    run_training()


# cpu로 훈련
# C:\Open_CV\.venv\Scripts\python.exe C:\Open_CV\train.py
# loading Roboflow workspace...
# loading Roboflow project...
# 🚀 학습을 시작합니다. 사용 장치: cpu
# 📂 불러올 yaml 경로: C:\Open_CV\My-First-Project-1\data.yaml
# Ultralytics 8.4.115  Python-3.13.12 torch-2.13.0+cpu CPU (Intel Core i7-6700 3.40GHz)
# engine\trainer: agnostic_nms=False, amp=True, angle=1.0, augment=False, auto_augment=randaugment, batch=16, bgr=0.0, box=7.5, cache=False, cfg=None, channels_last=False, classes=None, close_mosaic=10, cls=0.5, cls_pw=0.0, cls_remap=True, compile=False, conf=None, copy_paste=0.0, copy_paste_mode=flip, cos_lr=False, cutmix=0.0, data=C:\Open_CV\My-First-Project-1\data.yaml, degrees=0.0, deterministic=True, device=cpu, dfl=1.5, dgrad=0.5, dis=6.0, distill_model=None, dlam=1.0, dlog=1.0, dnn=False, dropout=0.0, dynamic=False, embed=None, end2end=None, epochs=50, erasing=0.4, exist_ok=True, fliplr=0.5, flipud=0.0, format=torchscript, fraction=1.0, freeze=None, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, iou=0.7, keras=False, kobj=1.0, line_width=None, lr0=0.01, lrf=0.01, mask_ratio=4, max_det=300, mixup=0.0, mode=train, model=yolov8n.pt, momentum=0.937, mosaic=1.0, multi_scale=0.0, name=custom_yolo, nbs=64, nms=False, opset=None, optimize=False, optimizer=auto, overlap_mask=True, patience=100, perspective=0.0, plots=True, pose=12.0, pretrained=True, profile=False, project=my_runs, quantize=None, rect=False, resume=False, retina_masks=False, rle=1.0, save=True, save_conf=False, save_crop=False, save_dir=C:\Open_CV\runs\detect\my_runs\custom_yolo, save_frames=False, save_json=False, save_period=-1, save_txt=False, scale=0.5, seed=0, shear=0.0, show=False, show_boxes=True, show_conf=True, show_labels=True, simplify=True, single_cls=False, source=None, split=val, stream_buffer=False, task=detect, time=None, tracker=tracktrack.yaml, translate=0.1, val=True, verbose=True, vid_stride=1, visualize=False, warmup_bias_lr=0.1, warmup_epochs=3.0, warmup_momentum=0.8, weight_decay=0.0005, workers=0, workspace=None
# Downloading https://ultralytics.com/assets/Arial.ttf to 'C:\Users\Administrator\AppData\Roaming\Ultralytics\Arial.ttf': 100% ━━━━━━━━━━━━ 755.1KB 5.5MB/s 0.1s
# Overriding model.yaml nc=80 with nc=1
#
#                    from  n    params  module                                       arguments
#   0                  -1  1       464  ultralytics.nn.modules.conv.Conv             [3, 16, 3, 2]
#   1                  -1  1      4672  ultralytics.nn.modules.conv.Conv             [16, 32, 3, 2]
#   2                  -1  1      7360  ultralytics.nn.modules.block.C2f             [32, 32, 1, True]
#   3                  -1  1     18560  ultralytics.nn.modules.conv.Conv             [32, 64, 3, 2]
#   4                  -1  2     49664  ultralytics.nn.modules.block.C2f             [64, 64, 2, True]
#   5                  -1  1     73984  ultralytics.nn.modules.conv.Conv             [64, 128, 3, 2]
#   6                  -1  2    197632  ultralytics.nn.modules.block.C2f             [128, 128, 2, True]
#   7                  -1  1    295424  ultralytics.nn.modules.conv.Conv             [128, 256, 3, 2]
#   8                  -1  1    460288  ultralytics.nn.modules.block.C2f             [256, 256, 1, True]
#   9                  -1  1    164608  ultralytics.nn.modules.block.SPPF            [256, 256, 5]
#  10                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']
#  11             [-1, 6]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  12                  -1  1    148224  ultralytics.nn.modules.block.C2f             [384, 128, 1]
#  13                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']
#  14             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  15                  -1  1     37248  ultralytics.nn.modules.block.C2f             [192, 64, 1]
#  16                  -1  1     36992  ultralytics.nn.modules.conv.Conv             [64, 64, 3, 2]
#  17            [-1, 12]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  18                  -1  1    123648  ultralytics.nn.modules.block.C2f             [192, 128, 1]
#  19                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]
#  20             [-1, 9]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  21                  -1  1    493056  ultralytics.nn.modules.block.C2f             [384, 256, 1]
#  22        [15, 18, 21]  1    751507  ultralytics.nn.modules.head.Detect           [1, 16, None, [64, 128, 256]]
# Model summary: 130 layers, 3,011,043 parameters, 3,011,027 gradients, 8.2 GFLOPs
#
# Transferred 319/355 items from pretrained weights
# Freezing layer 'model.22.dfl.conv.weight'
# train: Fast image access  (ping: 0.10.0 ms, read: 501.687.2 MB/s, size: 89.9 KB)
# train: Scanning C:\Open_CV\My-First-Project-1\train\labels... 9 images, 1 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 9/9 796.4it/s 0.0s
# train: New cache created: C:\Open_CV\My-First-Project-1\train\labels.cache
# WARNING Box and segment counts should be equal, but got len(segments) = 3, len(boxes) = 8. To resolve this only boxes will be used and all segments will be removed. To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset.
# val: Fast image access  (ping: 0.10.0 ms, read: 478.961.3 MB/s, size: 89.8 KB)
# val: Scanning C:\Open_CV\My-First-Project-1\valid\labels... 3 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 3/3 1.3Kit/s 0.0s
# val: New cache created: C:\Open_CV\My-First-Project-1\valid\labels.cache
# WARNING Box and segment counts should be equal, but got len(segments) = 1, len(boxes) = 3. To resolve this only boxes will be used and all segments will be removed. To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset.
# optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically...
# optimizer: AdamW(lr=0.002, momentum=0.9) with parameter groups 57 weight(decay=0.0), 64 weight(decay=0.0005), 63 bias(decay=0.0)
# Plotting labels to C:\Open_CV\runs\detect\my_runs\custom_yolo\labels.jpg...
# Image sizes 640 train, 640 val
# Using 0 dataloader workers
# Logging results to C:\Open_CV\runs\detect\my_runs\custom_yolo
# Starting training for 50 epochs...
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        1/50         0G      1.139      3.457      1.114         14        640: 100% ━━━━━━━━━━━━ 1/1 16.5s/it 16.5s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 1.1it/s 0.9s
#                    all          3          3    0.00333          1      0.373      0.146
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        2/50         0G      1.568      3.951      1.447         15        640: 100% ━━━━━━━━━━━━ 1/1 3.6s/it 3.6s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.3it/s 0.3s
#                    all          3          3    0.00333          1      0.373      0.146
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        3/50         0G      1.146      3.306      1.084         21        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 2.1it/s 0.5s
#                    all          3          3    0.00333          1      0.373      0.146
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        4/50         0G      1.012      3.355      1.001         17        640: 100% ━━━━━━━━━━━━ 1/1 3.7s/it 3.7s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.0it/s 0.3s
#                    all          3          3    0.00333          1      0.279     0.0634
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        5/50         0G      2.393      3.998      2.338         16        640: 100% ━━━━━━━━━━━━ 1/1 3.2s/it 3.2s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.8it/s 0.3s
#                    all          3          3    0.00333          1      0.279     0.0634
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        6/50         0G      1.787      3.507      1.425         14        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.3it/s 0.2s
#                    all          3          3    0.00333          1      0.279     0.0634
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        7/50         0G      2.233      3.655      2.209         15        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.1it/s 0.2s
#                    all          3          3    0.00333          1     0.0367     0.0186
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        8/50         0G      2.106      4.667      1.952         15        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.0it/s 0.2s
#                    all          3          3    0.00333          1     0.0367     0.0186
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        9/50         0G      2.014      4.685       1.85         13        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.9it/s 0.3s
#                    all          3          3    0.00333          1     0.0367     0.0186
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       10/50         0G      2.282      4.646      1.947         15        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.0it/s 0.2s
#                    all          3          3    0.00222      0.667     0.0364    0.00573
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       11/50         0G      1.819      3.493      1.571         21        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.2it/s 0.3s
#                    all          3          3    0.00222      0.667     0.0364    0.00573
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       12/50         0G       1.97      3.745      1.888         18        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.9it/s 0.3s
#                    all          3          3    0.00222      0.667     0.0364    0.00573
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       13/50         0G       1.79      3.921      1.692         16        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.1it/s 0.2s
#                    all          3          3    0.00222      0.667    0.00482    0.00104
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       14/50         0G      1.565      3.406      1.432         15        640: 100% ━━━━━━━━━━━━ 1/1 2.7s/it 2.7s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.9it/s 0.3s
#                    all          3          3    0.00222      0.667    0.00482    0.00104
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       15/50         0G      1.712      3.241      1.464         20        640: 100% ━━━━━━━━━━━━ 1/1 3.4s/it 3.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.3it/s 0.3s
#                    all          3          3    0.00222      0.667    0.00482    0.00104
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       16/50         0G      1.583      3.172      1.474         21        640: 100% ━━━━━━━━━━━━ 1/1 3.1s/it 3.1s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.3s
#                    all          3          3          0          0          0          0
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       17/50         0G      1.503       2.87      1.235         14        640: 100% ━━━━━━━━━━━━ 1/1 3.2s/it 3.2s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                    all          3          3          0          0          0          0
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       18/50         0G      1.432      3.016      1.284         12        640: 100% ━━━━━━━━━━━━ 1/1 3.1s/it 3.1s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.1it/s 0.2s
#                    all          3          3          0          0          0          0
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       19/50         0G       1.83      3.352      1.521         13        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.5it/s 0.3s
#                    all          3          3    0.00333          1    0.00509    0.00293
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       20/50         0G      1.756      3.092      1.563         14        640: 100% ━━━━━━━━━━━━ 1/1 3.1s/it 3.1s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.6it/s 0.3s
#                    all          3          3    0.00333          1    0.00509    0.00293
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       21/50         0G      1.691      2.931      1.641         18        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.8it/s 0.3s
#                    all          3          3    0.00333          1    0.00509    0.00293
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       22/50         0G      1.517      2.236      1.387         18        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                    all          3          3    0.00333          1     0.0084     0.0029
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       23/50         0G        1.4      2.696      1.343         14        640: 100% ━━━━━━━━━━━━ 1/1 4.0s/it 4.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.1it/s 0.3s
#                    all          3          3    0.00333          1     0.0084     0.0029
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       24/50         0G      1.276      2.299      1.169         20        640: 100% ━━━━━━━━━━━━ 1/1 3.2s/it 3.2s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.4it/s 0.3s
#                    all          3          3    0.00333          1     0.0084     0.0029
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       25/50         0G      1.244      2.232      1.246         20        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.5it/s 0.3s
#                    all          3          3    0.00333          1      0.365     0.0524
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       26/50         0G      1.622      2.549      1.551         16        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.3it/s 0.3s
#                    all          3          3    0.00333          1      0.365     0.0524
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       27/50         0G      1.284      2.282      1.305         13        640: 100% ━━━━━━━━━━━━ 1/1 3.1s/it 3.1s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.6it/s 0.3s
#                    all          3          3    0.00333          1      0.365     0.0524
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       28/50         0G      1.207      2.244      1.337         15        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.4it/s 0.3s
#                    all          3          3    0.00333          1      0.913      0.309
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       29/50         0G      1.209      1.926      1.184         15        640: 100% ━━━━━━━━━━━━ 1/1 2.6s/it 2.6s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.1it/s 0.3s
#                    all          3          3    0.00333          1      0.913      0.309
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       30/50         0G      1.303      1.936      1.181         18        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.3it/s 0.3s
#                    all          3          3    0.00333          1      0.913      0.309
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       31/50         0G      1.359      1.986       1.42         17        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.1it/s 0.2s
#                    all          3          3     0.0264          1      0.913      0.261
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       32/50         0G      1.314      2.308      1.333         15        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.9it/s 0.3s
#                    all          3          3     0.0264          1      0.913      0.261
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       33/50         0G       1.26      1.985      1.242         18        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.4it/s 0.3s
#                    all          3          3     0.0264          1      0.913      0.261
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       34/50         0G        1.3      1.686      1.271         21        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.2it/s 0.3s
#                    all          3          3    0.00796          1      0.995      0.269
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       35/50         0G      1.143      2.008      1.155         13        640: 100% ━━━━━━━━━━━━ 1/1 4.7s/it 4.7s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.0it/s 0.3s
#                    all          3          3    0.00796          1      0.995      0.269
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       36/50         0G      1.351      1.757      1.361         20        640: 100% ━━━━━━━━━━━━ 1/1 3.4s/it 3.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.8it/s 0.3s
#                    all          3          3    0.00796          1      0.995      0.269
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       37/50         0G      1.013      1.803      1.143         13        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.3it/s 0.2s
#                    all          3          3    0.00333          1      0.863      0.307
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       38/50         0G      1.038      1.932      1.141         11        640: 100% ━━━━━━━━━━━━ 1/1 2.7s/it 2.7s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.0it/s 0.2s
#                    all          3          3    0.00333          1      0.863      0.307
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       39/50         0G     0.9158      1.734        1.1         18        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.6it/s 0.3s
#                    all          3          3    0.00333          1      0.863      0.307
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       40/50         0G      1.262      2.156      1.257         12        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.8it/s 0.3s
#                    all          3          3    0.00919          1       0.83      0.335
# Closing dataloader mosaic
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       41/50         0G      1.031      2.444      1.209          8        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.0it/s 0.3s
#                    all          3          3    0.00919          1       0.83      0.335
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       42/50         0G      1.147      2.917      1.367          7        640: 100% ━━━━━━━━━━━━ 1/1 3.3s/it 3.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                    all          3          3    0.00919          1       0.83      0.335
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       43/50         0G      1.234       2.37      1.219          8        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.6it/s 0.3s
#                    all          3          3      0.101          1      0.995       0.51
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       44/50         0G        1.1      2.628      1.422          8        640: 100% ━━━━━━━━━━━━ 1/1 2.7s/it 2.7s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.5it/s 0.3s
#                    all          3          3      0.101          1      0.995       0.51
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       45/50         0G      1.399      2.762      1.112          8        640: 100% ━━━━━━━━━━━━ 1/1 3.0s/it 3.0s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.5it/s 0.3s
#                    all          3          3      0.101          1      0.995       0.51
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       46/50         0G       1.27      2.641      1.334          8        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.9it/s 0.3s
#                    all          3          3      0.377          1      0.995      0.413
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       47/50         0G      1.161      2.344       1.16          8        640: 100% ━━━━━━━━━━━━ 1/1 2.7s/it 2.7s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.5it/s 0.3s
#                    all          3          3      0.377          1      0.995      0.413
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       48/50         0G      1.012      2.197      1.066          8        640: 100% ━━━━━━━━━━━━ 1/1 2.9s/it 2.9s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.4it/s 0.3s
#                    all          3          3      0.377          1      0.995      0.413
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       49/50         0G     0.9422      2.056      1.121          8        640: 100% ━━━━━━━━━━━━ 1/1 2.8s/it 2.8s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.8it/s 0.3s
#                    all          3          3      0.533          1      0.995      0.416
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       50/50         0G      1.075      2.112      1.127          8        640: 100% ━━━━━━━━━━━━ 1/1 2.6s/it 2.6s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.4it/s 0.3s
#                    all          3          3      0.533          1      0.995      0.416
#
# 50 epochs completed in 0.055 hours.
# Optimizer stripped from C:\Open_CV\runs\detect\my_runs\custom_yolo\weights\last.pt, 6.2MB
# Optimizer stripped from C:\Open_CV\runs\detect\my_runs\custom_yolo\weights\best.pt, 6.2MB
#
# Validating C:\Open_CV\runs\detect\my_runs\custom_yolo\weights\best.pt...
# Ultralytics 8.4.115  Python-3.13.12 torch-2.13.0+cpu CPU (Intel Core i7-6700 3.40GHz)
# Model summary (fused): 73 layers, 3,005,843 parameters, 0 gradients, 8.1 GFLOPs
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.0it/s 0.2s
#                    all          3          3        0.1          1      0.995       0.51
# Speed: 1.0ms preprocess, 47.9ms inference, 0.0ms loss, 2.6ms postprocess per image
# Results saved to C:\Open_CV\runs\detect\my_runs\custom_yolo
#
# ✅ 학습이 완료되었습니다!
# 훈련된 모델 가중치: 'runs/detect/my_runs/custom_yolo/weights/best.pt'
#
# Process finished with exit code 0


# gpu로 훈련
# (.venv) C:\Open_CV>pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# Looking in indexes: https://download.pytorch.org/whl/cu118
# Collecting torch
#   Downloading torch-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl.metadata (27 kB)
# Collecting torchvision
#   Downloading torchvision-0.22.1%2Bcu118-cp313-cp313-win_amd64.whl.metadata (6.3 kB)
# Collecting torchaudio
#   Downloading torchaudio-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl.metadata (6.8 kB)
# Requirement already satisfied: filelock in .\.venv\Lib\site-packages (from torch) (3.32.2)
# Requirement already satisfied: typing-extensions>=4.10.0 in .\.venv\Lib\site-packages (from torch) (4.16.0)
# Requirement already satisfied: sympy>=1.13.3 in .\.venv\Lib\site-packages (from torch) (1.14.0)
# Requirement already satisfied: networkx in .\.venv\Lib\site-packages (from torch) (3.6.1)
# Requirement already satisfied: jinja2 in .\.venv\Lib\site-packages (from torch) (3.1.6)
# Requirement already satisfied: fsspec in .\.venv\Lib\site-packages (from torch) (2026.7.0)
# Requirement already satisfied: setuptools in .\.venv\Lib\site-packages (from torch) (83.0.0)
# Requirement already satisfied: numpy in .\.venv\Lib\site-packages (from torchvision) (2.3.5)
# Requirement already satisfied: pillow!=8.3.*,>=5.3.0 in .\.venv\Lib\site-packages (from torchvision) (12.3.0)
# Requirement already satisfied: mpmath<1.4,>=1.1.0 in .\.venv\Lib\site-packages (from sympy>=1.13.3->torch) (1.3.0)
# Requirement already satisfied: MarkupSafe>=2.0 in .\.venv\Lib\site-packages (from jinja2->torch) (3.0.3)
# Downloading torch-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl (2817.2 MB)
#    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.8/2.8 GB ?  0:02:42
# Downloading torchvision-0.22.1%2Bcu118-cp313-cp313-win_amd64.whl (5.5 MB)
#    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 5.5/5.5 MB 21.8 MB/s  0:00:00
# Downloading torchaudio-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl (4.1 MB)
#    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.1/4.1 MB 4.2 MB/s  0:00:00
# Installing collected packages: torch, torchvision, torchaudio
# Successfully installed torch-2.7.1+cu118 torchaudio-2.7.1+cu118 torchvision-0.22.1+cu118
#
# (.venv) C:\Open_CV>python train.py
# loading Roboflow workspace...
# loading Roboflow project...
# 🚀 학습을 시작합니다. 사용 장치: cuda
# 📂 불러올 yaml 경로: C:\Open_CV\My-First-Project-1\data.yaml
# Ultralytics 8.4.115  Python-3.13.12 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce GTX 1060 3GB, 3072MiB)
# engine\trainer: agnostic_nms=False, amp=True, angle=1.0, augment=False, auto_augment=randaugment, batch=16, bgr=0.0, box=7.5, cache=False, cfg=None, channels_last=False, classes=None, close_mosaic=10, cls=0.5, cls_pw=0.0, cls_remap=True, compile=False, conf=None, copy_paste=0.0, copy_paste_mode=flip, cos_lr=False, cutmix=0.0, data=C:\Open_CV\My-First-Project-1\data.yaml, degrees=0.0, deterministic=True, device=0, dfl=1.5, dgrad=0.5, dis=6.0, distill_model=None, dlam=1.0, dlog=1.0, dnn=False, dropout=0.0, dynamic=False, embed=None, end2end=None, epochs=50, erasing=0.4, exist_ok=True, fliplr=0.5, flipud=0.0, format=torchscript, fraction=1.0, freeze=None, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, iou=0.7, keras=False, kobj=1.0, line_width=None, lr0=0.01, lrf=0.01, mask_ratio=4, max_det=300, mixup=0.0, mode=train, model=yolov8n.pt, momentum=0.937, mosaic=1.0, multi_scale=0.0, name=custom_yolo, nbs=64, nms=False, opset=None, optimize=False, optimizer=auto, overlap_mask=True, patience=100, perspective=0.0, plots=True, pose=12.0, pretrained=True, profile=False, project=my_runs, quantize=None, rect=False, resume=False, retina_masks=False, rle=1.0, save=True, save_conf=False, save_crop=False, save_dir=C:\Open_CV\runs\detect\my_runs\custom_yolo, save_frames=False, save_json=False, save_period=-1, save_txt=False, scale=0.5, seed=0, shear=0.0, show=False, show_boxes=True, show_conf=True, show_labels=True, simplify=True, single_cls=False, source=None, split=val, stream_buffer=False, task=detect, time=None, tracker=tracktrack.yaml, translate=0.1, val=True, verbose=True, vid_stride=1, visualize=False, warmup_bias_lr=0.1, warmup_epochs=3.0, warmup_momentum=0.8, weight_decay=0.0005, workers=0, workspace=None
# Overriding model.yaml nc=80 with nc=1
#
#                    from  n    params  module                                       arguments
#   0                  -1  1       464  ultralytics.nn.modules.conv.Conv             [3, 16, 3, 2]
#   1                  -1  1      4672  ultralytics.nn.modules.conv.Conv             [16, 32, 3, 2]
#   2                  -1  1      7360  ultralytics.nn.modules.block.C2f             [32, 32, 1, True]
#   3                  -1  1     18560  ultralytics.nn.modules.conv.Conv             [32, 64, 3, 2]
#   4                  -1  2     49664  ultralytics.nn.modules.block.C2f             [64, 64, 2, True]
#   5                  -1  1     73984  ultralytics.nn.modules.conv.Conv             [64, 128, 3, 2]
#   6                  -1  2    197632  ultralytics.nn.modules.block.C2f             [128, 128, 2, True]
#   7                  -1  1    295424  ultralytics.nn.modules.conv.Conv             [128, 256, 3, 2]
#   8                  -1  1    460288  ultralytics.nn.modules.block.C2f             [256, 256, 1, True]
#   9                  -1  1    164608  ultralytics.nn.modules.block.SPPF            [256, 256, 5]
#  10                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']
#  11             [-1, 6]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  12                  -1  1    148224  ultralytics.nn.modules.block.C2f             [384, 128, 1]
#  13                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']
#  14             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  15                  -1  1     37248  ultralytics.nn.modules.block.C2f             [192, 64, 1]
#  16                  -1  1     36992  ultralytics.nn.modules.conv.Conv             [64, 64, 3, 2]
#  17            [-1, 12]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  18                  -1  1    123648  ultralytics.nn.modules.block.C2f             [192, 128, 1]
#  19                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]
#  20             [-1, 9]  1         0  ultralytics.nn.modules.conv.Concat           [1]
#  21                  -1  1    493056  ultralytics.nn.modules.block.C2f             [384, 256, 1]
#  22        [15, 18, 21]  1    751507  ultralytics.nn.modules.head.Detect           [1, 16, None, [64, 128, 256]]
# Model summary: 130 layers, 3,011,043 parameters, 3,011,027 gradients, 8.2 GFLOPs
#
# Transferred 319/355 items from pretrained weights
# Freezing layer 'model.22.dfl.conv.weight'
# AMP: running Automatic Mixed Precision (AMP) checks...
# Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt to 'yolo26n.pt': 100% ━━━━━━━━━━━━ 5.3MB 22.6MB/s 0.2s
# AMP: checks passed
# train: Fast image access  (ping: 1.31.4 ms, read: 64.49.1 MB/s, size: 89.9 KB)
# train: Scanning C:\Open_CV\My-First-Project-1\train\labels.cache... 9 images, 1 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 9/9 2.2Mit/s 0.0s
# WARNING Box and segment counts should be equal, but got len(segments) = 3, len(boxes) = 8. To resolve this only boxes will be used and all segments will be removed. To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset.
# val: Fast image access  (ping: 0.60.0 ms, read: 66.81.7 MB/s, size: 89.8 KB)
# val: Scanning C:\Open_CV\My-First-Project-1\valid\labels.cache... 3 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 3/3 1.3Mit/s 0.0s
# WARNING Box and segment counts should be equal, but got len(segments) = 1, len(boxes) = 3. To resolve this only boxes will be used and all segments will be removed. To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset.
# optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically...
# optimizer: AdamW(lr=0.002, momentum=0.9) with parameter groups 57 weight(decay=0.0), 64 weight(decay=0.0005), 63 bias(decay=0.0)
# Plotting labels to C:\Open_CV\runs\detect\my_runs\custom_yolo\labels.jpg...
# Image sizes 640 train, 640 val
# Using 0 dataloader workers
# Logging results to C:\Open_CV\runs\detect\my_runs\custom_yolo
# Starting training for 50 epochs...
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        1/50      1.14G      1.141      3.453      1.118         14        640: 100% ━━━━━━━━━━━━ 1/1 2.5s/it 2.5s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 4.9it/s 0.2s
#                    all          3          3    0.00333          1      0.312      0.143
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        2/50      1.14G      1.573       3.96      1.452         15        640: 100% ━━━━━━━━━━━━ 1/1 2.2it/s 0.5s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 7.4it/s 0.1s
#                    all          3          3    0.00333          1      0.312      0.143
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        3/50      1.16G      1.147      3.304      1.081         21        640: 100% ━━━━━━━━━━━━ 1/1 2.5it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 7.9it/s 0.1s
#                    all          3          3    0.00333          1      0.312      0.143
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        4/50      1.16G      1.008      3.366      1.001         17        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.2it/s 0.1s
#                    all          3          3    0.00333          1      0.332      0.188
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        5/50      1.16G      1.026       3.22      1.038         16        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.9it/s 0.1s
#                    all          3          3    0.00333          1      0.332      0.188
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        6/50      1.16G      1.464      3.528      1.289         14        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.6it/s 0.1s
#                    all          3          3    0.00333          1      0.332      0.188
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        7/50      1.17G      1.182       3.26      1.123         15        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.3it/s 0.1s
#                    all          3          3    0.00333          1      0.356      0.178
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        8/50      1.17G      1.426      3.457      1.238         15        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.6it/s 0.1s
#                    all          3          3    0.00333          1      0.356      0.178
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#        9/50      1.17G      1.488      4.047      1.366         13        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.2it/s 0.1s
#                    all          3          3    0.00333          1      0.356      0.178
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       10/50      1.17G      1.246      3.584      1.192         15        640: 100% ━━━━━━━━━━━━ 1/1 2.4it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.7it/s 0.1s
#                    all          3          3    0.00333          1       0.39      0.239
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       11/50      1.17G      1.444      3.142      1.164         21        640: 100% ━━━━━━━━━━━━ 1/1 3.0it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.3it/s 0.1s
#                    all          3          3    0.00333          1       0.39      0.239
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       12/50      1.17G      1.311      3.205      1.233         18        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.5it/s 0.1s
#                    all          3          3    0.00333          1       0.39      0.239
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       13/50      1.17G      1.257       3.58      1.137         16        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.7it/s 0.1s
#                    all          3          3    0.00333          1      0.426      0.289
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       14/50      1.17G      1.419      3.629      1.289         15        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.8it/s 0.1s
#                    all          3          3    0.00333          1      0.426      0.289
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       15/50      1.17G      1.285      3.294      1.144         20        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.8it/s 0.1s
#                    all          3          3    0.00333          1      0.426      0.289
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       16/50      1.17G      1.028      3.111      1.121         21        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.6it/s 0.1s
#                    all          3          3    0.00333          1      0.365      0.259
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       17/50      1.17G      1.084       3.37       1.05         14        640: 100% ━━━━━━━━━━━━ 1/1 2.5it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.9it/s 0.1s
#                    all          3          3    0.00333          1      0.365      0.259
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       18/50      1.17G      1.291      3.496      1.079         12        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.3it/s 0.1s
#                    all          3          3    0.00333          1      0.365      0.259
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       19/50      1.17G      1.231      3.668      1.235         13        640: 100% ━━━━━━━━━━━━ 1/1 2.6it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.9it/s 0.1s
#                    all          3          3    0.00333          1      0.342      0.241
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       20/50      1.17G      1.514      3.703      1.428         14        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.1it/s 0.1s
#                    all          3          3    0.00333          1      0.342      0.241
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       21/50      1.17G      1.462      3.309      1.434         18        640: 100% ━━━━━━━━━━━━ 1/1 2.2it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.1it/s 0.1s
#                    all          3          3    0.00333          1      0.342      0.241
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       22/50      1.17G      1.315      3.277      1.201         18        640: 100% ━━━━━━━━━━━━ 1/1 1.8it/s 0.5s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.3it/s 0.1s
#                    all          3          3    0.00333          1    0.00998    0.00489
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       23/50      1.19G      2.068      4.249      1.926         14        640: 100% ━━━━━━━━━━━━ 1/1 2.5it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.4it/s 0.1s
#                    all          3          3    0.00333          1    0.00998    0.00489
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       24/50      1.19G      2.034      3.693      1.769         20        640: 100% ━━━━━━━━━━━━ 1/1 3.0it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.4it/s 0.1s
#                    all          3          3    0.00333          1    0.00998    0.00489
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       25/50      1.21G      1.873      3.099      1.827         20        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.5it/s 0.1s
#                    all          3          3    0.00333          1     0.0267     0.0087
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       26/50      1.22G      1.439      3.142      1.382         16        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.6it/s 0.1s
#                    all          3          3    0.00333          1     0.0267     0.0087
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       27/50      1.22G      1.572      3.179      1.547         13        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.4it/s 0.1s
#                    all          3          3    0.00333          1     0.0267     0.0087
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       28/50      1.22G       1.75      2.878      1.648         15        640: 100% ━━━━━━━━━━━━ 1/1 2.6it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.8it/s 0.1s
#                    all          3          3    0.00333          1      0.181     0.0543
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       29/50      1.22G      1.559      3.191      1.373         15        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.8it/s 0.1s
#                    all          3          3    0.00333          1      0.181     0.0543
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       30/50      1.22G      1.568      2.544      1.316         18        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.4it/s 0.1s
#                    all          3          3    0.00333          1      0.181     0.0543
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       31/50      1.22G      1.524      2.842      1.392         17        640: 100% ━━━━━━━━━━━━ 1/1 2.6it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.3it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.621
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       32/50      1.23G      1.629      2.714      1.608         15        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.3it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.621
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       33/50      1.23G      1.334       2.22      1.335         18        640: 100% ━━━━━━━━━━━━ 1/1 2.6it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.5it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.621
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       34/50      1.23G      1.133      1.987       1.18         21        640: 100% ━━━━━━━━━━━━ 1/1 2.6it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.0it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.515
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       35/50      1.23G      1.104      2.389      1.087         13        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.4it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.515
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       36/50      1.23G      1.419      2.308      1.324         20        640: 100% ━━━━━━━━━━━━ 1/1 2.6it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.7it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.515
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       37/50      1.24G     0.9844      2.243      1.097         13        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.1it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.686
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       38/50      1.24G       1.39      2.561      1.332         11        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.2it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.686
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       39/50      1.24G      1.144      2.214       1.12         18        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.1it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.686
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       40/50      1.24G      1.243      2.639      1.255         12        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.3it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.631
# Closing dataloader mosaic
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       41/50      1.24G       1.34      2.716      1.349          8        640: 100% ━━━━━━━━━━━━ 1/1 3.1it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 7.7it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.631
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       42/50      1.24G      1.274      3.316      1.332          7        640: 100% ━━━━━━━━━━━━ 1/1 3.1it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.0it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.631
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       43/50      1.24G      1.314      2.997      1.293          8        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.3it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.369
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       44/50      1.24G      1.189      2.868      1.453          8        640: 100% ━━━━━━━━━━━━ 1/1 3.0it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 3.4it/s 0.3s
#                    all          3          3    0.00333          1      0.995      0.369
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       45/50      1.24G      1.291      3.088      1.126          8        640: 100% ━━━━━━━━━━━━ 1/1 2.7it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.9it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.369
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       46/50      1.24G      1.309      3.179      1.247          8        640: 100% ━━━━━━━━━━━━ 1/1 2.4it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.6it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.358
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       47/50      1.24G      1.247      2.776      1.208          8        640: 100% ━━━━━━━━━━━━ 1/1 2.9it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.2it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.358
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       48/50      1.24G      1.104      2.383      1.147          8        640: 100% ━━━━━━━━━━━━ 1/1 3.0it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.4it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.358
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       49/50      1.24G      1.036      2.573      1.098          8        640: 100% ━━━━━━━━━━━━ 1/1 2.8it/s 0.4s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.8it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.316
#
#       Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
#       50/50      1.24G     0.9603       2.52      1.101          8        640: 100% ━━━━━━━━━━━━ 1/1 3.1it/s 0.3s
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 9.4it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.316
#
# 50 epochs completed in 0.013 hours.
# Optimizer stripped from C:\Open_CV\runs\detect\my_runs\custom_yolo\weights\last.pt, 6.2MB
# Optimizer stripped from C:\Open_CV\runs\detect\my_runs\custom_yolo\weights\best.pt, 6.2MB
#
# Validating C:\Open_CV\runs\detect\my_runs\custom_yolo\weights\best.pt...
# Ultralytics 8.4.115  Python-3.13.12 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce GTX 1060 3GB, 3072MiB)
# Model summary (fused): 73 layers, 3,005,843 parameters, 0 gradients, 8.1 GFLOPs
#                  Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 1/1 8.9it/s 0.1s
#                    all          3          3    0.00333          1      0.995      0.686
# Speed: 0.3ms preprocess, 5.0ms inference, 0.0ms loss, 3.9ms postprocess per image
# Results saved to C:\Open_CV\runs\detect\my_runs\custom_yolo
#
# ✅ 학습이 완료되었습니다!
# 훈련된 모델 가중치: 'runs/detect/my_runs/custom_yolo/weights/best.pt'
#
# (.venv) C:\Open_CV>