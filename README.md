# CDefficient

## Associated Publications

If you use this work or any part of this repository in your research, please cite the following paper:

https://github.com/cwwang1979/CDefficient

- (Under submission) Data-Efficient Deep Learning for Robust and Real-Time Traffic Sign Recognition on In-Vehicle Hardware

## Setup

#### Requirements

- Ubuntu 18.04
- GPU memory >= 16 GB
- GPU driver version >= 530.30.02
- CUDA >= 12.1
- Python (3.8.20), opencv-python (4.11.0.86), PyTorch (2.4.1), torchvision (0.19.1).

#### Download

Download the data, scripts, configuration file, and models from the [zip](https://drive.google.com/drive/folders/1RZd-cJa6yQfPlutP70p8vEumJ4yMMWQl?usp=drive_link).

After extracting `CDefficient.zip`, the five trained checkpoints for the German traffic sign dataset are located in `CDefficient/Proposed_5fold_model/`.

```text
CDefficient/Proposed_5fold_model/
├── f1.pt
├── f2.pt
├── f3.pt
├── f4.pt
└── f5.pt
```

Each checkpoint corresponds to the fold with the same number. The DRIVE AGX Thor model was exported from `f1.pt`.

## Steps

#### 1. Installation

```bash
# Create and activate the conda environment
conda create -n CDefficient_Detector python=3.8 -y
conda activate CDefficient_Detector

# Install the required package
pip install ultralytics==8.3.27
```

#### 2. Data format

Place the dataset in `../traffic_sign_dataset/` with the following structure. In each `f1_data_path.yaml` through `f5_data_path.yaml`, set `path` to the absolute path of the corresponding fold directory.

```text
../traffic_sign_dataset/
├── f1/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
├── f2/
├── f3/
├── f4/
└── f5/
```

Each fold uses the same structure. Each label file has the same stem as its image and contains one line per object:

```text
<class_id> <x_center> <y_center> <width> <height>
```

#### 3. Inference

To generate traffic sign predictions for all five folds, run:

```bash
python inference.py --stage predict --model Proposed_5fold_model --source "../traffic_sign_dataset" --imgsz 1024 --save_txt=True --project "./inference_result" --name Proposed --fold 5
```

| Argument | Description |
| --- | --- |
| `--stage` | Use `predict` for inference. |
| `--model` | Directory containing the trained weights `f1.pt` through `f5.pt`. |
| `--source` | Dataset directory containing `f1/` through `f5/`. |
| `--imgsz` | Inference image size. |
| `--save_txt` | Save predicted classes and bounding boxes to text files. |
| `--project` | Output directory. |
| `--name` | Run name. |
| `--fold` | Use `5` to run each checkpoint on its corresponding fold's test images. |

Predictions are saved in `inference_result/Proposed/f1/labels/` through `f5/labels/`. Each line contains one detected object in the label format above, with box coordinates normalized to [0, 1].

## Training

Run this command to train all five folds from `CDefficient_Detector.pt`:

```bash
python train.py --model CDefficient_Detector.pt --data f1_data_path.yaml --epochs 500 --imgsz 1024 --batch 4 --device 0 --project trained_model --name CDefficient_Detector --augment=True --SetSamplingGP=True --SetFusion 0.5 --fold 5
```

| Argument | Description |
| --- | --- |
| `--model` | Initial weights for each fold. |
| `--data` | Path to `f1_data_path.yaml`. Place all five fold YAMLs in the same directory. |
| `--epochs` | Number of training epochs per fold. |
| `--imgsz` | Training image size. |
| `--batch` | Training batch size. |
| `--device` | GPU index. |
| `--project` | Output directory for training logs and weights. |
| `--name` | Run name. |
| `--augment` | Enable data augmentation. |
| `--SetSamplingGP` | Enable Mosaic augmentation. |
| `--SetFusion` | MixUp probability. |
| `--fold` | Use `5` to train folds 1 through 5. |

Each fold saves `best.pt` and `last.pt` under `trained_model/CDefficient_Detector/f<fold>/weights/`.

`Proposed_5fold_model/` contains the five trained Proposed models (`f1.pt` through `f5.pt`), ready for inference.

## Inference Time and Total Latency on NVIDIA DRIVE AGX Thor (In-Vehicle Hardware)

The benchmark runs the proposed TensorRT engine on the 241 German traffic sign test images from Fold 1. The recorded Thor environment used DRIVE OS 7.0.3, TensorRT 10.10.10, and CUDA 12.8.

#### 1. Prepare the files on Thor

The relevant files in `CDefficient.zip` are listed below. On Thor, extract the archive so that the three scripts and the benchmark executable are directly under `/data/TSD/`. The benchmark writes its results to this directory.

```text
CDefficient.zip/
├── run_thor_proposed_latency.sh
├── build_proposed_engine.sh
├── export_proposed_onnx.sh
├── traffic_sign_bench_nano
├── Proposed_5fold_model/
│   └── f1.pt
└── In-Vehicle_Model/
    ├── propose.engine
    └── propose.onnx
```

Make the benchmark executable and provide the Fold 1 test images at `/data/TSD/testsets/`. If the images are already there, skip the `ln` command. For the dataset layout shown above, with `traffic_sign_dataset` under `/data`, run on Thor

```bash
cd /data/TSD
chmod +x ./traffic_sign_bench_nano
ln -sT /data/traffic_sign_dataset/f1/images/test /data/TSD/testsets
```

If the dataset is elsewhere, replace `/data/traffic_sign_dataset/f1/images/test` with the absolute path to its Fold 1 test images.

#### 2. Measure latency with the supplied engine

```bash
cd /data/TSD
bash ./run_thor_proposed_latency.sh ./In-Vehicle_Model/propose.engine
```

The script runs 100 warm-up iterations, then times each of the 241 images once at batch size 1 with the FP16 engine. It uses a confidence threshold of 0.25, an NMS IoU threshold of 0.7, and a maximum of 300 detections per image.

At completion, the script prints the path to `propose/summary.csv`. Read the mean for the following two rows (milliseconds per image).

| Metric | Row in `summary.csv` | What it measures |
| --- | --- | --- |
| Inference Time | `gpu_inference_ms` | GPU time spent executing the TensorRT engine, measured with CUDA events. |
| Total Latency | `total_ms` | Elapsed time from the start of preprocessing a decoded image through inference and postprocessing to the final detections. |

The separate `image_to_result_ms` row also includes image loading and decoding. Each run creates a new `/data/TSD/proposed_latency_XXXXXX/` directory. Per-image timings are in `propose/latency.csv`.

#### 3. Model conversion (PT → ONNX → TensorRT engine)

**PT → ONNX on the Linux host.** To export `Proposed_5fold_model/f1.pt`, run these commands from the extracted archive directory in the training environment.

```bash
conda activate CDefficient_Detector
python -m pip install onnx
bash ./export_proposed_onnx.sh
```

The script reads `Proposed_5fold_model/f1.pt` directly, uses the input size and opset from `In-Vehicle_Model/propose.onnx`, and writes the new export to `model/propose.onnx`.

**ONNX → FP16 TensorRT engine on Thor.** With `trtexec` available, prepare its input directory on Thor.

```bash
cd /data/TSD
mkdir -p onnx_to_engine/onnx
```

Choose the ONNX file to build. For the supplied ONNX, run on Thor

```bash
cp In-Vehicle_Model/propose.onnx onnx_to_engine/onnx/propose.onnx
```

For a fresh export, send it from the Linux host instead. Replace `USER@THOR` with the SSH login for your Thor.

```bash
scp model/propose.onnx USER@THOR:/data/TSD/onnx_to_engine/onnx/propose.onnx
```

Then build the selected ONNX on Thor.

```bash
cd /data/TSD
bash ./build_proposed_engine.sh
```

The build script prints `OK:` followed by the new engine path. Replace `engine_XXXXXX` below with the directory name from that line to time the newly built engine.

```bash
bash ./run_thor_proposed_latency.sh /data/TSD/onnx_to_engine/engine_XXXXXX/propose.engine
```

## Chinese Traffic Signs (TT100K-45)

We additionally evaluated the proposed method on Chinese traffic signs using a 45-category subset of the Tsinghua-Tencent 100K (TT100K) dataset introduced by [Zhu et al. (CVPR 2016)](https://openaccess.thecvf.com/content_cvpr_2016/html/Zhu_Traffic-Sign_Detection_and_CVPR_2016_paper.html), with annotations from its 2021 release.

The model was trained from scratch for 500 epochs at an input resolution of 1024 × 1024 pixels and a batch size of 4. Weights trained on the German traffic sign dataset were not transferred.

#### 1. Files

The TT100K scripts, dataset configuration, and trained model are located in `CDefficient.zip/TT100K/`:

```text
CDefficient.zip/
└── TT100K/
    ├── prepare_tt100k_training.py
    ├── train_tt100k_from_scratch.py
    ├── val_tt100k_from_scratch.py
    ├── tt100k_45.yaml
    └── TT100K_Model/
        └── best.pt
```

| File | Description |
| --- | --- |
| `prepare_tt100k_training.py` | Prepare the fixed 45-category subset and convert the original annotations to YOLO format. |
| `train_tt100k_from_scratch.py` | Extract the model architecture from a checkpoint and train a randomly initialized 45-class model. |
| `val_tt100k_from_scratch.py` | Generate predictions for the test images. |
| `tt100k_45.yaml` | Dataset configuration containing the split paths and 45 class names. |
| `TT100K_Model/best.pt` | Trained TT100K-45 model for inference. |

Extract the archive and run the following steps from its `TT100K/` directory, using the CDefficient environment and the model modules used during training.

#### 2. Dataset preparation

Download and extract the 2021 dataset from the [official TT100K website](https://cg.cs.tsinghua.edu.cn/traffic-sign/). The original dataset includes:

```text
tt100k_2021/
├── marks/
├── other/
├── test/
├── train/
├── annotations_all.json
├── marks.jpg
├── report.pdf
└── test_result.pkl
```

Set `--root` to the extracted directory containing `annotations_all.json`, `train/`, `other/`, and `test/`:

```bash
python prepare_tt100k_training.py --root "/path/to/tt100k_2021"
```

The original training and test partitions are retained, consistent with the [Ultralytics TT100K dataset configuration](https://docs.ultralytics.com/datasets/detect/tt100k/). The original `other` partition is used for validation. No random repartitioning or five-fold cross-validation is performed.

The script retains images with valid annotations from the selected 45 categories and generates:

```text
tt100k_2021/tt100k_45/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── tt100k_45.yaml
├── class_mapping.json
├── class_counts.csv
└── dataset_audit.json
```

Images are linked to their original locations, so retain the original image directories.

| Split | Images | Annotated instances |
| --- | ---: | ---: |
| Training | 5,962 | 15,275 |
| Validation | 797 | 1,362 |
| Test | 2,979 | 7,575 |
| Total | 9,738 | 24,212 |

Use the generated `tt100k_45/tt100k_45.yaml` for training. If using the configuration supplied in the archive instead, update its `path` to the absolute path of the prepared `tt100k_45/` directory. Keep the class IDs and class-name order unchanged.

#### 3. Inference

Run inference from the extracted `TT100K/` directory:

```bash
python val_tt100k_from_scratch.py --model "./TT100K_Model/best.pt" --source "/path/to/tt100k_2021/tt100k_45/images/test" --imgsz 1024 --conf 0.5 --iou 0.7 --device 0 --save_txt=True --save_conf=True --project "./TT100K45_evaluation" --name Proposed_predictions
```

| Argument | Description |
| --- | --- |
| `--model` | Path to the trained TT100K-45 checkpoint. |
| `--source` | Path to the prepared test-image directory. |
| `--imgsz` | Inference image size. |
| `--conf` | Confidence threshold. |
| `--iou` | NMS IoU threshold. |
| `--device` | GPU index, or `cpu`. |
| `--save_txt` | Save prediction labels; accepts `True` or `False`. |
| `--save_conf` | Include confidence scores in prediction labels. |
| `--project` | Output directory. |
| `--name` | Run name. |

| Setting | Value |
| --- | --- |
| Input size | `1024` |
| Confidence threshold | `0.5` |
| NMS IoU threshold | `0.7` |
| Class-agnostic NMS | `False` |
| Save prediction labels | `True` |
| Save confidence scores | `True` |

For a new run, predictions are saved in `TT100K45_evaluation/Proposed_predictions/labels/`. Each line contains:

```text
<class_id> <x_center> <y_center> <width> <height> <confidence>
```

Box coordinates are normalized to [0, 1]. Repeated runs may create an incremented output directory.

#### 4. Training

To train a new model from scratch, run:

```bash
python train_tt100k_from_scratch.py \
  --model "./TT100K_Model/best.pt" \
  --data "/path/to/tt100k_2021/tt100k_45/tt100k_45.yaml" \
  --epochs 500 --imgsz 1024 --batch 4 --device 0 \
  --seed 0 --mosaic 1.0 --mixup 0.0 \
  --project "./trained_model/TT100K" \
  --name "YOLOv11m_500_1024_4_TT100K45_scratch_seed0"
```

| Argument | Description |
| --- | --- |
| `--model` | Architecture-source checkpoint; `--source-pt` and `--architecture` remain supported aliases. |
| `--data` | Path to the generated dataset YAML. |
| `--epochs` | Number of training epochs. |
| `--imgsz` | Training image size. |
| `--batch` | Training batch size. |
| `--device` | GPU index. |
| `--seed` | Random seed. |
| `--mosaic` | Mosaic probability. |
| `--mixup` | MixUp probability. |
| `--project` | Output directory for logs and weights. |
| `--name` | Run name. |
| `--check-only` | Check architecture extraction without training. |

All relative command-line paths are resolved from the current working directory. Replace `/path/to/tt100k_2021` with the actual extracted dataset location. No source-code path edits are required when these arguments are supplied.

The supplied checkpoint is used only to recover the model architecture. The script constructs a new model from the extracted architecture and trains it with `pretrained=False` and `resume=False`; checkpoint weights are not transferred. Add `--check-only` to verify architecture extraction without starting training.

Training outputs are saved under `trained_model/TT100K/YOLOv11m_500_1024_4_TT100K45_scratch_seed0/`, including `weights/best.pt` and `weights/last.pt`.

#### Dataset Citation

If you use the TT100K dataset, please cite its original publication:

```bibtex
@InProceedings{Zhu_2016_CVPR,
  author    = {Zhu, Zhe and Liang, Dun and Zhang, Songhai and
               Huang, Xiaolei and Li, Baoli and Hu, Shimin},
  title     = {Traffic-Sign Detection and Classification in the Wild},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision
               and Pattern Recognition (CVPR)},
  year      = {2016},
  pages     = {2110--2118}
}
```

## Acknowledgements

Research supported by the NVIDIA Academic Grant Program using NVIDIA DRIVE AGX Thor Developer Kit.

## License

This Python source code is released under a creative commons license, which allows for personal and research use only. For a commercial license please contact Prof Ching-Wei Wang. You can view a license summary here:  
http://creativecommons.org/licenses/by-nc/4.0/

## Contact

Prof. Ching-Wei Wang  
cweiwang@mail.ntust.edu.tw; cwwang1979@gmail.com
