# Finetune a Yolov9 model for Frigate

Follow this guide to get your own finetuned model by <del>pulling snapshots from your Frigate instance</del>, labeling data using label-studio and finetuning using ultralytics tools.
consider dropping a star if you found this guide helpful~~

# Requirements

- Python
- Docker
- yolo cli
- Linux/WSL

# Hardware Requirements

- Beefy GPU
- Time

# Guide
Let's get into it

## Clone the repo
$` git clone https://github.com/Alexorzi/Frigate-Finetune`

## Create the python env
$`python -m venv .venv`

$`source .venv/bin/activate`

$`pip install -r requirements.txt`

## Fetch Frigate snapshots

TODO

## Label Data
let's start label studio

`docker run -it -e DATA_UPLOAD_MAX_NUMBER_FILES=10000 -p 8080:8080 -v $(pwd)/label-studio:/label-studio/data heartexlabs/label-studio:latest`

now connect to [http://localhost:8080](http://localhost:8080) and create an account if needed.

Create Project -> Data import (drop all images in the frigate_events folder in here) -> Labeling setup, select "Object detection with bounding Boxes"

In the labeling interface delete all labels and add the ones you want to finetune.
in my case "Cat", leave the rest as is.
Save.

Now open the Project, click "Label All Tasks"
Here for each photo in the dataset you have to set the correct bounding boxes and then press submit at the bottom.
you can select the object boxes by pressing "1","2" etc on the keyboard.

Images can contain multiple boxes or none at all, try to set the boxes in the most precise way, stopping at the object borders.

![Labels](./docs/img/labels.png)

After you label the whole dataset, aim for a dataset of around 1000 images, depending on how hard and unique the object you are trying to train on is.

in my case my cameras capture at an angled top down view, with a weird angle and also with night vision. So the original model saw very few examples in the baseline dataset (COCO), so i need quite a lot of images but you might get away with a smaller dataset.

## Export the dataset

When you are done you can go back to the main dataset view and click "Export".

Here select "Yolo with Images" and click "Export", it might take a while.

It will prompt you to save a .zip file.
save it as "dataset.zip" and move it to the root of this repo folder.

## Adapt dataset, we need our dataset in yolov9 format
just run `python 2_unpack_dataset_to_yolov9.py` and it should look for dataset.zip and create a folder called dataset that should look like this
```
Frigate-Finetune$ ls dataset

data.yaml  images  labels
```

## Training
These are nice defaults, training can last multiple hours/days depending on how big the dataset is and which size model you are finetuning.
usually the small model is fine but you can choose between multiple model sizes:
| Model | Use case |
|-------|----------|
| `yolov9t.pt` | Tiny — CPU/weak iGPU |
| `yolov9s.pt` | **Small — recommended for Frigate** |
| `yolov9m.pt` | Medium |
| `yolov9c.pt` | Compact — discrete GPU |
| `yolov9e.pt` | Large — high accuracy |

just swap the model in the model= parameter in the next command.

if you have a (relatively) beefy GPU you can also increase image size (imgsz=) to 640 (remember to change it in all next commands and in the frigate config)

with an Intel Arc A750 i run yolov9c.pt and 640 image size

Now start training
```
yolo detect train \
  data=./dataset/data.yaml \
  model=yolov9s.pt \
  epochs=100 \
  imgsz=320 \
  batch=1 \
  cache=ram \
  device=0 \
  name=frigate-yolov9 \
  close_mosaic=15

```

you should see something like this while finetuning
```
Plotting labels to /home/alex/github/Frigate-Finetune/runs/detect/frigate-yolov9/labels.jpg... 
Image sizes 320 train, 320 val
Using 8 dataloader workers
Logging results to /home/alex/github/Frigate-Finetune/runs/detect/frigate-yolov9
Starting training for 100 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/100     0.273G       2.46      8.546      1.673          0        320: 5% ╸─────────── 62/1077 7.3it/s 11.9s<2:19
```


On my hardware (Nvidia 5060 Ti 16GB VRAM) training the small model on 1k assets lasted 4 hours.
At the end you should see something like this:

```
100 epochs completed in 4.527 hours.
Optimizer stripped from /home/alex/github/Frigate-Finetune/runs/detect/frigate-yolov9/weights/last.pt, 15.2MB
Optimizer stripped from /home/alex/github/Frigate-Finetune/runs/detect/frigate-yolov9/weights/best.pt, 15.2MB

Validating /home/alex/github/Frigate-Finetune/runs/detect/frigate-yolov9/weights/best.pt...
Ultralytics 8.4.75 🚀 Python-3.10.12 torch-2.12.1+cu130 CUDA:0 (NVIDIA GeForce RTX 5060 Ti, 16311MiB)
YOLOv9s summary (fused): 197 layers, 7,167,862 parameters, 0 gradients, 26.7 GFLOPs
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 135/135 25.5it/s 5.3s
                   all        270        278      0.946      0.878      0.931      0.573
                   cat        160        191      0.941      0.848      0.915      0.532
                person         83         87      0.952      0.907      0.946      0.615
Speed: 0.3ms preprocess, 11.0ms inference, 0.0ms loss, 0.9ms postprocess per image
Results saved to /home/alex/github/Frigate-Finetune/runs/detect/frigate-yolov9
```

A folder called runs should have been created, this is the output folder of the run.
```
Frigate-Finetune$ ls runs/detect/frigate-yolov9/weights/
best.pt  last.pt
```
You should see these two weights, the one we want to use is best.pt


## Validation

Let's validate the model to check if it's working properly
```
 yolo detect val   model=runs/detect/frigate-yolov9/weights/best.pt   data=dataset/data.yaml   imgsz=320

Ultralytics 8.4.75 🚀 Python-3.10.12 torch-2.12.1+cu130 CUDA:0 (NVIDIA GeForce RTX 5060 Ti, 16311MiB)
YOLOv9s summary (fused): 197 layers, 7,167,862 parameters, 0 gradients, 26.7 GFLOPs
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 219.7±11.4 MB/s, size: 216.2 KB)
val: Scanning /home/alex/github/Frigate-Finetune/dataset/labels/val.cache... 270 images, 59 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 270/270 70.8Mit/s 0.0s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 17/17 10.4it/s 1.6s
                   all        270        278      0.933      0.879      0.931      0.572
                   cat        160        191      0.937       0.85      0.915      0.531
                person         83         87      0.929      0.908      0.946      0.613
Speed: 0.1ms preprocess, 2.2ms inference, 0.0ms loss, 0.8ms postprocess per image
Results saved to /home/alex/github/Frigate-Finetune/runs/detect/val-2
💡 Learn more at https://docs.ultralytics.com/modes/val
VS Code: view Ultralytics VS Code Extension ⚡ at https://docs.ultralytics.com/integrations/vscode

```

Let's test the model on an image, place an image called `test.jpg` or `test.png` (change source= accordingly) at the root of this repo
```
yolo detect predict \
  model=runs/detect/frigate-yolov9/weights/best.pt \
  source=test.png \
  imgsz=320
```
you will find the result in `runs/detect/predict/test.jpg`
![test](docs/img/result.jpg)

## Export model

Now we need to export the weights in a format Frigate can run. There are mainly 2 formats depending on which hardware you want to run the inference on: `onnx` for AMD(ROCm), Nvidia GPUs and CPUs, and `openvino` for Intel/ARC GPUs.

```
# OpenVINO
$ yolo export model=runs/detect/frigate-yolov9/weights/best.pt format=openvino imgsz=320 half=True

# ONNX
$ yolo export model=runs/detect/frigate-yolov9/weights/best.pt format=onnx imgsz=320 simplify=True half=True

# ONNX + CPU
$ yolo export model=runs/detect/frigate-yolov9/weights/best.pt format=onnx imgsz=320 simplify=True
```
the output file will be in either `runs/detect/frigate-yolov9/weights/best_openvino_model` (folder) or `runs/detect/frigate-yolov9/weights/best.onnx`

## Frigate config
move the file or folder to /config/model_cache/ in the Frigate container.
follow the Frigate docs to write a config entry for the model [here](https://docs.frigate.video/configuration/object_detectors/#yolo-v3-v4-v7-v9)

# TODO
Download snapshots unlabeled from Frigate (move them manually for now)
Maybe more label_studio images

# Credits
[Frigate NVR](https://github.com/blakeblackshear/frigate) amazing foss NVR

[Label Studio](https://github.com/HumanSignal/label-studio) straightforward labeling platform

[Ultralytics](https://www.ultralytics.com) and their Discord Group for support

![cow](docs/img/kek.png)