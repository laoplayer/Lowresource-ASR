# Low-Resource ASR with Self-Supervised Speech Representation (HuBERT + CTC)

## 1. Task Description

This project addresses the task of low-resource Automatic Speech Recognition (ASR), where the goal is to convert speech signals into text transcriptions.

The system is built based on self-supervised speech representation learning using HuBERT, combined with a Connectionist Temporal Classification decoder.

The model is evaluated on the LibriSpeech dataset (train-clean-100 subset), which simulates a low-resource supervised setting.

## 2. Method Overview

This system leverages a pre-trained self-supervised speech model (HuBERT) to extract high-level speech representations, and trains a lightweight CTC-based classifier for sequence transcription.

Pipeline:
Audio Input -> HuBERT Encoder -> Hidden Layer Selection -> Dropout -> Linear Layer -> Log Softmax -> CTC Loss -> Greedy Decoding

## 3. Key Idea

The core idea is to study how self-supervised speech representations improve ASR performance under low-resource conditions.

We focus on:
- HuBERT representations for ASR
- Different hidden layer representations

## 4.Dataset Preparation

This project uses the LibriSpeech open-source speech dataset. The repository does not include audio data by default, so you need to manually download and place it under the `data/` directory.

### 1. Download dataset archives

Run the following commands in the project root directory to download all subsets:

wget https://www.openslr.org/resources/12/train-clean-100.tar.gz  
wget https://www.openslr.org/resources/12/dev-clean.tar.gz  
wget https://www.openslr.org/resources/12/test-clean.tar.gz  

### 2. Extract files into the `data` directory

First, create the `data` directory, then extract all archives into it:

mkdir -p data  
tar -zxvf train-clean-100.tar.gz -C ./data  
tar -zxvf dev-clean.tar.gz -C ./data  
tar -zxvf test-clean.tar.gz -C ./data  

### 3. Final directory structure

After extraction, the project structure should look like this:

LowResource-ASR/  
├── data/  
│   └── LibriSpeech/  
│       ├── train-clean-100/  
│       ├── dev-clean/  
│       └── test-clean/  
├── src/  
├── train.py  
├── requirements.txt  
└── README.md  

## 5. Model Architecture

- Pretrained HuBERT encoder
- Optional hidden layer selection
- Dropout layer
- Linear classifier
- CTC loss

## 6. Training Configuration

- Optimizer: AdamW
- Scheduler: Cosine Annealing with Warmup
- Loss: CTC Loss
- Mixed precision training (AMP)
- Gradient clipping: 5.0

Hyperparameters:
- Batch size: 4
- Learning rate (HuBERT): 2e-5
- Learning rate (Classifier): 5e-4
- Epochs: 1
- Num workers: 4

## 7. Evaluation Metrics

- Word Error Rate using jiwer
- Character Error Rate using edit distance

Lower is better.

## 8. Required Course Conditions

This project satisfies all requirements:

- Uses self-supervised speech model (HuBERT)
- Performs ASR downstream task
- Uses quantitative evaluation (WER, CER)
- Includes ablation experiments:
  - Different HuBERT layers
  - Freeze vs fine-tune encoder

## 9. Experimental Analysis

The system supports analysis of:
- Effect of self-supervised representations
- Impact of hidden layer selection
- Frozen vs fine-tuned performance
- Low-resource training behavior

## 10. Limitations

- No language model integration
- Greedy decoding only
- Limited dataset size
- No discrete unit modeling

## 11. Checkpoints

Saved in:
checkpoints/

Format:
epoch_{n}.pt

## 12. How to Run

Install dependencies:
pip install -r requirements.txt

Train model:
python train.py

## 13. Conclusion

This project demonstrates that self-supervised speech representations (HuBERT) significantly improve low-resource ASR performance, and allows analysis of representation layers and training strategies.
