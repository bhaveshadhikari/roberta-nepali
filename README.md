# RoBERTa Continued Pre-training for Nepali Lyrics

This notebook demonstrates the process of taking a pre-trained RoBERTa model and continuing its pre-training on a custom dataset, specifically Nepali song lyrics. It also includes steps to explore the word embeddings of the pre-trained model to find similar words.

## Table of Contents

1.  Environment Setup
2.  Hugging Face Hub Login
3.  Load Pre-trained Model and Tokenizer
4.  Exploring Word Embeddings: Finding Similar Words
5.  Continued Pre-training using a Custom Dataset
    *   Dataset Loading and Splitting
    *   Tokenization
    *   Data Collator
    *   Training Arguments
    *   Trainer Initialization and Training
6.  Evaluation and Saving

## 1. Environment Setup

Installs necessary libraries such as `huggingface_hub`, `transformers`, `peft`, `trl`, and `tokenizers` to work with Hugging Face models and datasets.

## 2. Hugging Face Hub Login

Utilizes Kaggle Secrets to securely retrieve and use a Hugging Face token for authentication, enabling model pushing to the Hugging Face Hub.

## 3. Load Pre-trained Model and Tokenizer

Loads a pre-existing `roberta-finetuned` model and its corresponding tokenizer from the Hugging Face Hub. This serves as the base for further fine-tuning.

## 4. Exploring Word Embeddings: Finding Similar Words

This section demonstrates how to leverage the pre-trained model's embeddings to find words semantically similar to a given target word (e.g., 'प्रेम').

-   **Tokenization**: The target word is tokenized to obtain its numerical ID.
-   **Embedding Extraction**: The embedding vector for the target word and all other words in the vocabulary are extracted from the model's embedding layer.
-   **Cosine Similarity**: Cosine similarity is calculated between the target word's embedding and every other word's embedding.
-   **Filtering and Sorting**: Words are sorted by similarity, and a custom `is_inflection` function is used to filter out morphological variants and special tokens, presenting the top 10 most similar unique words.

### Examples:
![prem](similar_word/prem.png)
![chor](similar_word/chor.png)

## 5. Continued Pre-training using a Custom Dataset

This section outlines the steps for further pre-training the loaded RoBERTa model on a custom dataset of Nepali lyrics.

### Dataset Loading and Splitting

Loads a streaming CSV dataset (`lyrics_merged.csv`) and splits it into training and evaluation sets (85% train, 15% validation).

### Tokenization

Defines a `tokenize_function` to tokenize the text data, ensuring truncation to `max_length=512` (RoBERTa's maximum input length).

### Data Collator

Initializes a `DataCollatorForLanguageModeling` with `mlm=True` and `mlm_probability=0.15` for Masked Language Modeling, which is the standard pre-training objective for RoBERTa.

### Training Arguments

Configures `TrainingArguments` including:
-   `output_dir` for saving checkpoints.
-   `num_train_epochs` and `max_steps`.
-   Batch sizes (`per_device_train_batch_size`, `per_device_eval_batch_size`).
-   `learning_rate` and `weight_decay`.
-   Warmup steps, evaluation and saving strategies, logging settings, mixed precision (`fp16`), and `push_to_hub` to upload the model.

### Trainer Initialization and Training

Initializes the `Trainer` with the model, training arguments, datasets, data collator, and tokenizer. An `EarlyStoppingCallback` is included to prevent overfitting. The `trainer.train()` method then starts the continued pre-training process.

## 6. Evaluation and Saving

After training, the model is evaluated on the validation set, and the final metrics are logged. The fine-tuned model and tokenizer are then saved locally to `./roberta-finetuned` and optionally pushed to the Hugging Face Hub.