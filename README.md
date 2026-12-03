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

## Acknowledgements

Research supported by the NVIDIA Academic Grant Program using NVIDIA DRIVE AGX Thor Developer Kit.

## License

This Python source code is released under a creative commons license, which allows for personal and research use only. For a commercial license please contact Prof Ching-Wei Wang. You can view a license summary here:  
http://creativecommons.org/licenses/by-nc/4.0/

## Contact

Prof. Ching-Wei Wang  
cweiwang@mail.ntust.edu.tw; cwwang1979@gmail.com
