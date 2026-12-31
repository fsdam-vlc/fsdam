# FSDAM

**Few-Shot Driving Attention Modeling via Vision-Language Coupling**

WACV 2027

[Kaiser Hamid](https://kaiser-75.github.io/) · [Can Cui](https://cancui19.github.io/) · [Khandakar Ashrafi Akbar](https://khandakar-ashrafi-akbar.github.io/about-me/) · [Ziran Wang](https://ziranw.github.io/) · [Nade Liang](https://scholar.google.com/citations?user=w6e-GSgAAAAJ)

[Project page](https://fsdam-vlc.github.io/) · [Paper](https://arxiv.org/abs/2511.12708) · [Video demo](https://youtu.be/KCpqhram0K8)

Where is a driver looking, and why might their attention shift? FSDAM learns to predict a gaze map and explain the driver’s current and anticipated focus from 90 annotated examples.

<p align="center">
  <img src="assets/demo.gif" width="1080" alt="FSDAM demo showing predicted driver attention and explanations for driving scenes">
</p>

## Setup

Run the commands from the repository root. Use Python 3.10 and a PyTorch installation compatible with your hardware. Inference uses OpenCV, and the saliency metrics use `audtorch`.

```bash
conda create -n fsdam python=3.10 -y
conda activate fsdam
python -m pip install -r model/requirements.txt opencv-python audtorch
```

The default vision-language backbone is `llava-hf/llava-v1.6-mistral-7b-hf`. See [model/config.py](model/config.py) for the model, prompt, data paths, and training settings.

## Inference

Place `.jpg`, `.jpeg`, or `.png` frames directly in `input_rgb/`. Supply a trained checkpoint at `model/checkpoints/fsdam/fsdam_best.pt`, or train one using the instructions below. To use other paths, edit `INPUT_RGB_DIR`, `OUT_DIR`, and `CKPT_PATH` in [model/infer.py](model/infer.py).

```bash
python model/infer.py
```

For an input named `000123.jpg`, the script writes three files under `inference_output/000123/`.

| File | Contents |
| --- | --- |
| `prediction_overlay.png` | Gaze heatmap over the input frame |
| `prediction_gaze.npy` | Raw gaze prediction as a NumPy array |
| `prediction.json` | Input filename and generated explanation |

## Training

Prepare the frames, ground-truth gaze maps, and caption annotations. The default paths in [model/config.py](model/config.py) follow this layout.

```text
model/few_shot_dataset/caption_gaze/
├── bdda_train.json
├── bdda_val.json
├── train/
│   ├── camera/
│   └── gaze/
└── val/
    ├── camera/
    └── gaze/
```

Each annotation file contains a JSON array. The [data loader](model/dataloader.py) looks for the **same filename, including the extension**, in the split’s `camera/` and `gaze/` folders. Provide an `image` filename and an `answer` caption. The loader also accepts an `id` with a `.png` file and captions from a `gpt` entry in `conversations`.

Adjust the paths, batch size, and number of epochs in `model/config.py`, then run the training script.

```bash
python model/train.py
```

By default, [model/train.py](model/train.py) saves `fsdam_best.pt`, `fsdam_last.pt`, and `train_log.jsonl` in `model/checkpoints/fsdam/`.

## Evaluation

The [evaluation directory](eval/) contains caption and gaze metrics. The saliency functions, adapted from LLada, accept predictions and targets of matching shape `[B, 1, H, W]`.

```python
from eval.saliency_metrices import CC, KLDivergence, SIM
```

## Citation

If you use FSDAM in your research, please cite the paper.

```bibtex
@misc{hamid2026fsdamfewshotdrivingattention,
  title={FSDAM: Few-Shot Driving Attention Modeling via Vision-Language Coupling},
  author={Hamid, Kaiser and Cui, Can and Akbar, Khandakar Ashrafi and Wang, Ziran and Liang, Nade},
  year={2026},
  eprint={2511.12708},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.12708}
}
```

## License

The code is released under the [MIT License](LICENSE).
