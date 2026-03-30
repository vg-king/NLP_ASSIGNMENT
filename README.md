# NLP Assignment: BERT Long Sequence Limitation (Part 2)

## Student Details
- **Name:** Vishnu Gupta
- **Roll No:** 2305586

## Project Overview
This assignment explores how standard BERT handles long documents and compares multiple approaches to overcome the 512-token input limit.

The script trains and evaluates four methods on the IMDb sentiment classification dataset:
1. **Truncated Baseline** (first 512 tokens only)
2. **Sliding Window + Mean Pooling**
3. **Sliding Window + Max Pooling**
4. **Hierarchical BERT** (sentence-level encoding + document transformer)

Evaluation metrics reported:
- Accuracy
- F1 Score
- Training Time
- Model Size (MB)

## What Is Implemented
The assignment file includes the following important fixes/improvements:
- Shuffled subsampling for balanced class representation
- Class distribution sanity checks before training
- Chunk size capped at 510 tokens (+ [CLS]/[SEP] = 512)
- Dedicated sentence dataset for hierarchical model
- Proper collate functions for each data format
- Classification report printing after evaluation

## Project Structure
- `Assignment.py` - Main script containing:
  - Dataset loading
  - Model definitions
  - Data preprocessing/chunking logic
  - Training and evaluation pipeline
  - Final metrics summary table

## Requirements
Install dependencies before running:

```bash
pip install torch transformers datasets scikit-learn nltk numpy
```

## How to Run
From the project folder, execute:

```bash
python Assignment.py
```

## Expected Output
The script prints:
- Device and model information
- Label distribution checks
- Epoch-wise training loss for each method
- Classification report for each model
- Final comparison table with all metrics

## Notes
- Default sample sizes are:
  - `NUM_TRAIN = 500`
  - `NUM_TEST = 100`
- You can increase these values in `Assignment.py` for more robust results (at the cost of longer training time).
- If CUDA is available, training runs on GPU automatically.
