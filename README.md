# Whisper-Small + LoRA: Hindi ASR

Parameter-efficient fine-tuning (PEFT) of OpenAI's `openai/whisper-small` model using **LoRA (Low-Rank Adaptation)** on the **Google FLEURS (`hi_in`)** Hindi speech dataset.

## Overview

Pre-trained `openai/whisper-small` exhibits a high Word Error Rate (**84.41% WER**) on zero-shot Hindi transcription. Instead of full fine-tuning (~243.5M parameters), this project applies LoRA adapters (`q_proj` and `v_proj` attention projections) to train only **0.73% (1,769,472)** of the model's parameters, reducing WER to **29.32%** and CER from **47.98% to 10.34%** on the FLEURS test split while producing a compact **~6.77 MB** adapter checkpoint.

## Results (`google/fleurs` — `hi_in` Test Split, 418 Samples)

| Metric | Base (`openai/whisper-small`) | Fine-Tuned (LoRA) | Change |
| :--- | :---: | :---: | :---: |
| **Word Error Rate (WER)** | 84.409% | **29.325%** | -55.084 pp (~65.3% relative reduction) |
| **Character Error Rate (CER)** | 47.981% | **10.338%** | -37.643 pp (~78.5% relative reduction) |
| **Real-Time Factor (RTF)** | 0.070 | **0.071** | ~14x faster than real-time |

> Evaluation uses Unicode NFC normalization, lowercasing, and punctuation stripping via `jiwer`. Exact numbers are recorded in [`results.json`](results.json).

## Project Structure

```text
fine_tunning with LoRA/
├── README.md
├── whisper_lora_hindi_asr.ipynb
├── results.json
└── whisper-lora-adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── README.md
```

## Training
2,115 training utterances, 500 steps, batch size 8, learning rate 1e-3
LoRA: r=16, alpha=32, dropout 0.05, on q_proj and v_proj
Trainable parameters: 1,769,472 of 243,504,384 (0.73%)

## Setup & Training Details

- **Base Model:** `openai/whisper-small` (243,504,384 total parameters)
- **Dataset:** `google/fleurs` (`hi_in`, Hindi)
  - Raw splits: `2,120` train / `239` validation / `418` test
  - After filtering (`labels <= 448` tokens and `seconds <= 30`): `2,115` train / `239` validation / `418` test
- **Audio Preprocessing (`librosa`):** 16 kHz mono resampling, silence trimming (`top_db=40`), log-Mel feature extraction via `WhisperProcessor`
- **LoRA Configuration (`peft`):**
  - `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `bias = "none"`
  - `target_modules = ["q_proj", "v_proj"]`
  - Trainable parameters: `1,769,472` (`0.7267%`)
- **Training (`Seq2SeqTrainer`):**
  - `max_steps = 500` (~1.89 epochs), `per_device_train_batch_size = 8`, `learning_rate = 1e-3`, `warmup_steps = 50`, `fp16 = True`
  - Runtime: ~12 minutes (`727.42s`) on a Google Colab T4 GPU
  - Training loss: `0.7129` (step 25) → `0.2062` (step 500), average `0.3280`

## Tech Stack

- Python, PyTorch (`fp16`)
- Hugging Face `transformers`, `datasets`, `peft`, `accelerate`
- `librosa`, `soundfile`, `jiwer`

## Usage (Load Trained LoRA Adapter for Inference)

```python
import librosa
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

base_model_id = "openai/whisper-small"
adapter_dir = "./whisper-lora-adapter"

processor = WhisperProcessor.from_pretrained(base_model_id, language="hindi", task="transcribe")
base_model = WhisperForConditionalGeneration.from_pretrained(base_model_id)
model = PeftModel.from_pretrained(base_model, adapter_dir)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device).eval()

audio, _ = librosa.load("sample_hindi.wav", sr=16000, mono=True)
audio, _ = librosa.effects.trim(audio, top_db=40)
inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

with torch.no_grad():
    predicted_ids = model.generate(input_features=inputs, language="hindi", task="transcribe")

transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
print(transcription)
```

## Reproducing Training

Open [`whisper_lora_hindi_asr.ipynb`](whisper_lora_hindi_asr.ipynb) in Google Colab with a **T4 GPU** runtime and run the cells top-to-bottom.
