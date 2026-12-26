<div align="center">

# Transformers

**Two Colab notebooks for hands-on work with Transformer models: fine-tuning GPT-2 on Shakespeare for next-word prediction, and looking inside BERT's self-attention with BertViz.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.53-FFD21E)
![Gradio](https://img.shields.io/badge/Gradio-demo-F97316?logo=gradio&logoColor=white)
![Colab](https://img.shields.io/badge/Run%20on-Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)

</div>

---

## What this repo explores

1. **Next-word prediction with a pretrained Transformer.** Take GPT-2, fine-tune it briefly on Shakespeare's plays, and serve it as a small text-completion app.
2. **How self-attention behaves.** Use BertViz to look at the attention weights of `bert-base-uncased` for a pair of sentences, at the level of one head, all heads, and individual query/key vectors.

Both notebooks were written and run on Google Colab with a T4 GPU (July 2025). The library versions in the badges are the ones shown in the saved notebook output (`transformers 4.53.1`, `torch 2.6.0+cu124`, Python 3.11).

## Notebooks

| Notebook | What it does | Open |
|---|---|---|
| [`Projects/Next_word_predictor_.ipynb`](Projects/Next_word_predictor_.ipynb) | Loads a Shakespeare plays CSV, builds a lowercase text corpus, fine-tunes GPT-2 (`gpt2`) as a causal language model, then wraps sampling-based generation in a Gradio app. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jihaan-Jain/Transformers/blob/main/Projects/Next_word_predictor_.ipynb) |
| [`SELF_ATTENTION_bertviz_cleaned.ipynb`](SELF_ATTENTION_bertviz_cleaned.ipynb) | Runs `bert-base-uncased` on a sentence pair with `output_attentions=True` and renders three BertViz views: head view, model view and neuron view. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jihaan-Jain/Transformers/blob/main/SELF_ATTENTION_bertviz_cleaned.ipynb) |

> The BertViz visualizations are interactive JavaScript. GitHub's notebook preview does not run JavaScript, so they show up blank there. Open the notebook in Colab or Jupyter to see them. This is also why the file is about 24 MB: the saved outputs contain the visualization scripts.

## 1. Next-word predictor (GPT-2 on Shakespeare)

### Pipeline

```mermaid
flowchart LR
    A["shakespeare-plays.csv<br/>(dherman/wc-demo, 5.8 MB)"] --> B["pandas<br/>read, drop nulls"]
    B --> C["Join every Line<br/>into one lowercase corpus"]
    C --> D["GPT2Tokenizer<br/>truncate to 1,024 tokens"]
    D --> E["Fine-tune GPT2LMHeadModel<br/>AdamW, lr 5e-5, 3 steps"]
    E --> F["model.generate<br/>top-k / top-p sampling"]
    F --> G["Gradio Interface<br/>'Shakespeare Generator'"]
```

### Data

- **Source:** `shakespeare-plays.csv` from the public [`dherman/wc-demo`](https://github.com/dherman/wc-demo) repo, downloaded with `wget` (6,124,558 bytes).
- **Loading:** `pd.read_csv(..., on_bad_lines="skip")`, then the four columns are renamed to `Title`, `ActSceneLine`, `Character`, `Line`.
- **Size and cleaning** (from the saved outputs):
  - 106,216 rows loaded.
  - 6 rows have a missing `Character`; `df.dropna()` removes them.
  - `df.duplicated().sum()` reports 136 duplicate rows. They are not removed.
- **Corpus:** every `Line` is joined with spaces and lowercased into one string.

### Model

`GPT2LMHeadModel` loaded from the `gpt2` checkpoint (GPT-2 small, about 124M parameters). The architecture printed in the notebook:

| Component | Value |
|---|---|
| Transformer blocks | 12 (`GPT2Block`) |
| Hidden size | 768 |
| MLP inner size | 3,072 (GELU) |
| Vocabulary | 50,257 BPE tokens |
| Max positions (context) | 1,024 |
| Dropout | 0.1 (embeddings, attention, residual) |
| LM head | `Linear(768 → 50,257)`, no bias |

### Training setup

- Optimizer: `AdamW`, learning rate `5e-5`.
- Input: the corpus tokenized with `max_length=1024, truncation=True`, so the input tensor is `torch.Size([1, 1024])`.
- Loop: 3 epochs over that one sequence, which means 3 gradient steps. Labels are the input ids (standard causal LM loss).

### Generation

`generate_text(prompt, max_length=50)` samples with `top_k=50`, `top_p=0.95`, `temperature=0.9`, `no_repeat_ngram_size=2`. A `gr.Interface` titled "Shakespeare Generator" exposes it as a text-in, text-out app; the notebook launched it with a temporary public share link.

### Results

Training loss printed by the training cell of `Projects/Next_word_predictor_.ipynb`:

| Epoch | Loss |
|---|---|
| 1 | 4.1123 |
| 2 | 3.9374 |
| 3 | 3.7622 |

This is training loss on the same 1,024-token sequence the model is being updated on. There is no validation split, perplexity measurement or saved sample generation in the notebook, so these numbers show the model fitting that sequence, not how well it generalizes.

## 2. Self-attention with BertViz

### Setup

- Model: `bert-base-uncased` (12 layers, 12 heads per layer), loaded with `output_attentions=True`.
- Input: a sentence pair, encoded with `encode_plus` so BERT sees `[CLS] A [SEP] B [SEP]` with segment ids:
  - Sentence A: `"The cat sat on the mat"`
  - Sentence B: `"The cat lay on the rug"`
- `sentence_b_start` is taken from the first `token_type_id == 1`, so BertViz can separate the two sentences.

### Views

| View | Call | What it shows |
|---|---|---|
| Head view | `head_view(attention, tokens, sentence_b_start)` | Attention from each token to every other token, for a selected layer and set of heads. |
| Model view | `model_view(attention, tokens, sentence_b_start)` | A grid of every layer × head, for spotting heads with distinct patterns at a glance. |
| Neuron view | `show(model, 'bert', tokenizer, sentence_a, sentence_b, layer=4, head=3)` | The query and key vectors behind one head's scores (layer 4, head 3), showing how the dot product produces each attention weight. Uses BertViz's own `transformers_neuron_view` BERT. |

### Results

This notebook is exploratory. All its outputs are interactive visualizations; there are no printed metrics or written observations saved in it.

## How to run

The quickest route is the **Open in Colab** badges above (choose a GPU runtime for the GPT-2 notebook). Both notebooks start with Colab-style shell commands (`!wget`, `!pip install`), which also work in a local Jupyter kernel where those tools exist.

To run locally you need Python 3.10+ and internet access to download the dataset and the Hugging Face checkpoints (about 548 MB for GPT-2 and 440 MB for BERT). Install the libraries the notebooks import:

**Windows PowerShell 5.1**

```powershell
git clone https://github.com/Jihaan-Jain/Transformers.git
cd Transformers
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch transformers pandas numpy gradio bertviz jupyter
jupyter notebook
```

**bash (Linux / macOS / Git Bash)**

```bash
git clone https://github.com/Jihaan-Jain/Transformers.git
cd Transformers
python -m venv .venv
source .venv/bin/activate      # Git Bash on Windows: source .venv/Scripts/activate
pip install torch transformers pandas numpy gradio bertviz jupyter
jupyter notebook
```

Notes:

- On Windows, `!wget` may not exist. Download the CSV in a terminal instead (`curl.exe -L -o shakespeare-plays.csv https://raw.githubusercontent.com/dherman/wc-demo/master/data/shakespeare-plays.csv`) and skip that cell.
- The GPT-2 fine-tuning step runs on CPU too, but slowly. The notebook was run on a T4 GPU.
- `demo.launch()` in Colab creates a temporary public `gradio.live` link. Locally it serves on `http://127.0.0.1:7860` by default.

## Limitations and next steps

- **Most of the corpus is unused.** Truncating to 1,024 tokens means GPT-2 is fine-tuned only on the opening lines of the corpus, a tiny fraction of the 106k lines. Chunking the full corpus into 1,024-token blocks (or using `Trainer` with a language-modeling data collator) would train on all of it.
- **No evaluation.** A held-out split with validation loss and perplexity before and after fine-tuning would show whether fine-tuning helps.
- **Only 3 optimizer steps.** The loss drop from 4.1123 to 3.7622 reflects fitting one sequence. A real run needs more steps, batching and a learning-rate schedule.
- **Duplicates and column labels.** The 136 duplicate rows are kept, and the renamed `Title` / `ActSceneLine` columns do not line up with the content shown in `df.head()`. Only `Line` is used for training, so this does not affect the model, but it is worth cleaning up.
- **The fine-tuned model is not saved.** Adding `model.save_pretrained(...)` (or pushing to the Hugging Face Hub) would let the Gradio app load it without retraining.
- **Attention notebook has no write-up.** A short note on what the visualizations show (for example, heads that attend to `[SEP]`, to the next token, or link `sat` with `lay`) would make it useful on GitHub without running it.
