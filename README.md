# AI-Assisted Resume Analysis

**Group members:** May Moh Moh and Shota Xu

This project evaluates whether a pretrained information extraction model can identify **skills, degrees, universities, job titles, and companies** in resumes. Exploratory analysis uses the training split. The model runs as shipped, and the evaluation uses five resumes from the cleaned test split.

## Dataset and model

- The notebook downloads the [C0ldSmi1e/resume-dataset](https://huggingface.co/datasets/C0ldSmi1e/resume-dataset) with `datasets.load_dataset("C0ldSmi1e/resume-dataset")` and converts the train and test splits to pandas DataFrames. The original run loaded 2,257 training rows and 200 test rows. The `text` column supplies model input, `category` supports exploratory analysis, and `skills`, `education`, and `experience` are inspected as reference fields. The Hugging Face card lists Apache-2.0. The dataset is downloaded at runtime and is excluded from this submission.
- [GLiNER2.5 Base](https://huggingface.co/fastino/gliner2.5-base-v1) is a pretrained, label-conditioned information extraction model from Fastino. The notebook loads `fastino/gliner2.5-base-v1` with `gliner2.AutoExtractor.from_pretrained` and calls `extract_entities` with the five labels above. There is no training or fine-tuning step.

The project uses Python, JupyterLab, Hugging Face Datasets, GLiNER2 with the local PyTorch backend, pandas, and Matplotlib. The original setup also listed `rouge-score`, which the evaluation code does not use.

## Resume processing and evaluation

1. Collapse whitespace while preserving case and punctuation, then remove empty texts, within-split duplicates, and test texts identical to a cleaned training text. The original run retained 2,253 training resumes and 200 test resumes.
2. Select the **first five** cleaned test rows. Split the entire text of each resume into consecutive, non-overlapping 2,000-character chunks. Run extraction on each chunk, then merge predictions per label and remove duplicate strings.
3. Build references for skills and job titles by splitting `skills` and `experience` on commas. Use the notebook's five manually specified sets of degree, university, and company references. These annotations are tied to the original test-row order.
4. Lowercase and collapse whitespace in both predictions and references. For each label and resume, compare the resulting sets by exact string matching. Pool true positives, false positives, and false negatives across the five resumes for each label, then compute precision, recall, and their harmonic mean (F1).

## Original results

| Extraction category | Resumes evaluated | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Skill | 5 | 0.320 | 0.297 | 0.308 |
| Degree | 5 | 0.800 | 0.500 | 0.615 |
| University | 5 | 0.545 | 0.667 | 0.600 |
| Job title | 5 | 0.104 | 0.421 | 0.167 |
| Company | 5 | 0.394 | 0.371 | 0.382 |

The [CSV](results/evaluation.csv) reproduces the three-decimal precision of the notebook's saved table. Degree had the highest F1 (0.615), university had the highest recall (0.667), and job title had the lowest precision (0.104) and F1 (0.167).

![Precision and recall by extraction category](results/figures/precision-recall.png)

![F1-score by extraction category](results/figures/f1-by-category.png)

### Representative extraction output

The model returned these entities for the fictional resume in the original notebook.

| Label | Extracted values |
| --- | --- |
| Skill | Docker, SQL, Python |
| Degree | Bachelor of Science |
| University | Example University |
| Job title | Software Engineering Intern |
| Company | Demo Technologies |

In the five real-resume examples, the model repeatedly emitted the literal placeholder `City, State` under `company`. Resume-level lists and the raw sample preview were removed for privacy. The notebook retains the manual reference annotations needed for the original evaluation.

## Limitations and future work

- The first five cleaned test resumes are a small, non-random sample. These results cannot establish performance across the dataset or on other resumes.
- Exact matching penalizes abbreviations, spelling variants, and valid partial matches. The comma-split `experience` field is an imperfect proxy for job titles, and manual references may be incomplete or ambiguous.
- Character-based chunk boundaries can split an entity or remove nearby context. The model sometimes missed degrees and classified non-company text as companies.
- Proposed follow-up work includes evaluating a larger sample, improving and validating the references, comparing exact matching with a documented alternative, and testing fine-tuning on correctly annotated resumes.

## Install and run

Use Python 3.12, an internet connection to download the dataset and checkpoint, and sufficient disk space for the dependencies and model cache. The checkpoint download is about 774 MB. The dependency file uses CPU PyTorch and targets Linux x86-64.

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab notebook/project.ipynb
```

Select the Python 3 kernel from the environment and run **Kernel → Restart Kernel and Run All Cells**. The notebook loads the dataset and model, writes four exploratory PNGs to the notebook working directory, prints extraction counts, and displays the evaluation table. The submission CSV and figures are snapshots of the original saved metrics.

## Reproducibility

The original experiment was run in Google Colab. Its package versions and Hugging Face revisions were not recorded. The dependency file specifies a local rerun environment. The notebook retains the original model and dataset identifiers, so upstream revisions can affect a rerun. Keep the same test-row order because the manual annotations are positional. The [project report](presentation.pdf) summarizes the original run.

A clean Linux x86-64 CPU run with Python 3.12 and the listed dependencies reproduced the fictional demonstration and all five rows of the saved evaluation table to three decimal places.
