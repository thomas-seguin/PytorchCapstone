# Food-101 Image Classification: Plain CNN vs ResNet

Convolutional neural networks trained **from scratch** on the [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) dataset, to answer two questions:

1. Do skip connections improve accuracy? An 18-layer plain CNN (Plain-18) is compared with the same network plus ResNet-style skip connections (ResNet-18).
2. How does performance change when the task grows from a 20-class subset to all 101 classes?

The project also tests regularization (label smoothing, weight decay, strong augmentation) and network width, compares the best model with Claude Sonnet 5.5 on 20 test images, and includes a small Streamlit app that classifies an uploaded photo.

## Results

Test top-1 accuracy (128×128 input, 60 epochs, trained from scratch):

| Model | Recipe | 20 classes | 101 classes |
|---|---|---|---|
| Plain-18 | Baseline | 74.5% | 71.4% |
| Plain-18 | Combined | 73.7% | 72.1% |
| ResNet-18 | Baseline | 76.3% | 74.2% |
| ResNet-18 | Combined | 81.7% | 76.7% |
| ResNet-18 (full width) | Combined | **82.5%** | **80.9%** |

*Combined* = label smoothing 0.1 + weight decay 1e-3 + strong augmentation.

- **Skip connections help**, at almost the same parameter count (2.80M vs 2.76M): +1.8 points on 20 classes and +2.8 on 101 at baseline.
- **Their bigger benefit is trainability.** Regularization raised ResNet-18 by 5.4 points but did not help Plain-18, which was already underfitting, so ResNet-18's lead grew to +8.0 / +4.6 points.
- **Width matters more with more classes:** doubling the channels added 4.2 points on 101 classes but only 0.8 on 20.
- **Best model:** full-width ResNet-18 (11.2M parameters), 80.9% top-1 and 95.2% top-5 on the 25,250 test images.
- **Claude comparison:** on the same 20 test images Claude Sonnet 5.5 scored 16/20 and our model 14/20.

## Project structure

```
FoodClassifier.ipynb   Full pipeline: data prep, models, training, experiments, results, export, Claude comparison
app/
  app.py               Streamlit app
  model.pt             Exported best model (TorchScript)
  model_meta.json      Class names and preprocessing settings for the app
models/
  *_results.json       One record per training run (settings and test scores)
  *_history.json       Per-epoch loss and accuracy for each run
  llm_comparison.json  Predictions of our model and Claude on the 20 comparison images
```

Model checkpoints (`models/*.pth`) and the dataset are not included in the repository because of their size.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Dataset

Download Food-101 (about 5 GB) into `data/`, for example with torchvision:

```python
from torchvision.datasets import Food101
Food101(root="data", download=True)
```

This creates `data/food-101/` with `images/` and `meta/`. The notebook's **Image Resize** cell then writes a resized copy to `data/food-101-144/` (shorter side 144 px), which all training uses.

### Notebook

Open `FoodClassifier.ipynb` and run the cells in order. The **Train** cell trains one model; the **Experiment queue** section runs several configurations in a row and saves each run's results to `models/`. The results overview and experiment comparison cells read those saved files, so they work without retraining.

The Claude comparison needs an Anthropic API key in the `ANTHROPIC_API_KEY` environment variable. Never put the key in the notebook.

### Streamlit app

```bash
streamlit run app/app.py
```

Upload a food photo and the app shows the model's top 5 predictions. To package a different trained model, run the **Export model for the app** cell.