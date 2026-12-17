
# PaperTrack

### Research Paper Track Classification Using Hybrid TF-IDF and SPECTER2 Features with Support Vector Machine

**CSC649 - Artificial Intelligence**  
Universiti Teknologi MARA (UiTM)

## 1. Project Overview

PaperTrack is an AI-powered research paper track classification system designed to assist conference organizers in recommending suitable research tracks based on research paper titles and abstracts.

The proposed approach combines lexical features extracted using Term Frequency-Inverse Document Frequency (TF-IDF) and semantic embeddings generated using SPECTER2 with a Linear Support Vector Machine (SVM) classifier.

## 2. Problem Statement

Manual research paper track assignment can be time-consuming, particularly when conference organizers receive a large number of submissions.

Research papers may also contain interdisciplinary topics, making consistent track assignment challenging.

PaperTrack aims to assist this process by providing automated research track recommendations while maintaining human verification.

## 3. Project Objectives

1. To investigate and compare lexical and semantic feature representations for research paper track classification.

2. To develop and evaluate an optimized hybrid TF-IDF and SPECTER2 classification model using Linear SVM.

3. To implement a functional web-based prototype for automated research paper track recommendation.

## 4. Supported Research Tracks

| Label | Research Track |
|---|---|
| 0 | Algorithms |
| 1 | NLP and Artificial Intelligence |
| 2 | Systems and Infrastructure |
| 3 | Computer Vision |

## 5. Main Features

- Manual research paper title and abstract input.
- PDF and DOCX document upload.
- Automatic title and abstract extraction.
- Editable extracted research information.
- Hybrid lexical and semantic feature extraction.
- Automated research track recommendation.
- Input validation.
- Processing time and feature dimension display.
- Human verification recommendation.

## 6. Dataset

Dataset source: arXiv CS Papers

https://huggingface.co/datasets/vrajpat3ll/arxiv-cs-papers

| Dataset Information | Value |
|---|---:|
| Original dataset size | 20,000 |
| Research tracks | 4 |
| Training samples | 3,200 |
| Final testing samples | 800 |
| Final testing samples per track | 200 |
| Cross-validation folds | 5 |
| Optimization runs | 75 |

The dataset contains research paper titles, abstracts, arXiv identifiers, research categories and classification labels.

The original dataset labels are retained as proxy labels for conference research tracks.

Paper identity grouping and near-duplicate detection were conducted to reduce potential data leakage. A fresh, group-disjoint held-out testing set was used for final evaluation.

The original dataset is not included in this repository and can be obtained from the dataset source above.

## 7. Proposed Methodology

### 7.1 Text Preprocessing

- Combine research paper title and abstract.
- Convert lexical input to lowercase.
- Remove unnecessary special characters.
- Normalize whitespace.
- Apply English stop-word filtering during TF-IDF extraction.

The original title and abstract are retained for SPECTER2 semantic feature extraction.

### 7.2 Feature Extraction

Two complementary feature representations are used:

- TF-IDF: lexical and research terminology representation.
- SPECTER2: scientific semantic representation.

### 7.3 Hybrid Feature Fusion

| Configuration | Value |
|---|---:|
| TF-IDF dimensions | 5,000 |
| SPECTER2 dimensions | 768 |
| TF-IDF weight | 1.0 |
| SPECTER2 weight | 0.5 |
| Hybrid dimensions | 5,768 |
| Normalization | L2 |
| Classifier | Linear SVM |
| Regularization parameter C | 1.0 |

Both feature representations are independently normalized before weighted concatenation. The combined hybrid representation is normalized again before classification.

The final configuration was selected through five-fold group-aware cross-validation.

## 8. System Architecture

```mermaid
flowchart TD
    A[Research Paper Input] --> B[Manual Input]
    A --> C[PDF or DOCX Upload]
    C --> D[Document Extraction]
    B --> E[Title and Abstract]
    D --> E
    E --> F[TF-IDF Feature Extraction]
    E --> G[SPECTER2 Feature Extraction]
    F --> H[Weighted Hybrid Feature Fusion]
    G --> H
    H --> I[Linear SVM Classifier]
    I --> J[Suggested Research Track]
    J --> K[Human Verification]
```

## 9. Experimental Results

### 9.1 Input Feature Comparison

Five-fold cross-validation results:

| Input Configuration | Macro F1-score |
|---|---:|
| Title Only | 84.29% |
| Abstract Only | 93.28% |
| Title and Abstract | 93.63% |

The combined title and abstract configuration was selected for subsequent experiments.

### 9.2 Final Model Comparison

All models were evaluated using the same fresh held-out testing set containing 800 research papers.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Naive Bayes | 93.38% | 93.42% | 93.38% | 93.37% |
| TF-IDF + Logistic Regression | 93.75% | 93.82% | 93.75% | 93.76% |
| TF-IDF + SVM | 94.13% | 94.18% | 94.13% | 94.14% |
| SPECTER2 + SVM | 94.50% | 94.55% | 94.50% | 94.52% |
| **Hybrid TF-IDF + SPECTER2 + SVM** | **95.00%** | **95.07%** | **95.00%** | **95.02%** |

The proposed hybrid model achieved the highest observed accuracy and macro F1-score among the evaluated models.

### 9.3 Per-Track Performance

| Research Track | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Algorithms | 98.98% | 97.50% | 98.24% |
| NLP and Artificial Intelligence | 93.07% | 94.00% | 93.53% |
| Systems and Infrastructure | 97.42% | 94.50% | 95.94% |
| Computer Vision | 90.82% | 94.00% | 92.38% |

### 9.4 Error Analysis

The proposed hybrid model correctly classified 760 out of 800 testing samples.

A total of 40 research papers were misclassified.

The most frequent confusion occurred between NLP and Artificial Intelligence and Computer Vision, accounting for 21 of the 40 misclassified samples.

Multi-category research papers showed a higher observed error rate than single-category papers.

Although the hybrid model achieved the highest observed performance, paired McNemar tests did not establish statistically significant improvements over the comparison models at the 0.05 significance level.

### 9.5 Computational Efficiency

The proposed hybrid model requires additional computational resources compared with traditional TF-IDF classifiers due to SPECTER2 embedding extraction.

This demonstrates a trade-off between classification performance and computational efficiency.

## 10. Technologies Used

- Python 3.12.10
- PyCharm
- Streamlit
- Scikit-learn
- PyTorch CPU
- Hugging Face Transformers
- Adapters
- Pandas
- NumPy
- SciPy
- PyMuPDF
- Python-docx
- Matplotlib
- Seaborn

## 11. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/nadhirahkashful-collab/PaperTrack-CSC649.git
cd PaperTrack-CSC649
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The original experimental environment was configured using Python 3.12.10 and CPU-based PyTorch on Windows.

The complete original package list is available in `requirements_full.txt`.

## 12. Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

The default Streamlit address is:

http://localhost:8501

An internet connection is required during the first launch if the pretrained SPECTER2 model and classification adapter have not been downloaded.

The trained classifier, TF-IDF vectorizer, configuration and required manifest files must be available in the project directory.

## 13. Using PaperTrack

### Manual Input

1. Select Manual Input.
2. Enter the research paper title.
3. Enter the research paper abstract.
4. Click the classification button.
5. Review the suggested research track.

### Document Upload

1. Select Upload Document.
2. Upload a text-based PDF or DOCX research paper.
3. Review the extracted title and abstract.
4. Edit the extracted information if necessary.
5. Click the classification button.
6. Review the suggested research track.

## 14. Project Limitations

- The system supports only four predefined research tracks.
- The dataset uses arXiv-derived labels as conference track proxies.
- The model performs single-label classification.
- Interdisciplinary papers may be difficult to classify.
- Out-of-domain research papers cannot currently be rejected automatically.
- SPECTER2 increases feature extraction time.
- SPECTER2 input is limited to 512 tokens.
- Document extraction accuracy depends on document formatting.
- Scanned PDF documents requiring OCR are not supported.
- External validation using actual conference submissions has not been conducted.

The classification output should be treated as a recommendation rather than a final conference track assignment.

## 15. Future Improvements

- Multi-label research paper classification.
- Out-of-domain detection.
- Confidence calibration.
- Improved document extraction.
- OCR support for scanned research papers.
- Computational efficiency optimization.
- Integration with conference management systems.
- External validation using actual conference submissions.

## 16. References and Resources

- arXiv CS Papers Dataset:
  https://huggingface.co/datasets/vrajpat3ll/arxiv-cs-papers

- SPECTER2 Base Model:
  https://huggingface.co/allenai/specter2_base

- SPECTER2 Classification Adapter:
  https://huggingface.co/allenai/specter2_classification

- SciRepEval:
  https://aclanthology.org/2023.emnlp-main.338/

- Scikit-learn Documentation:
  https://scikit-learn.org/

- Streamlit Documentation:
  https://docs.streamlit.io/

## 17. Group Members

| No. | Name |
|---|---|
| 1 | NURUL INSYIRAH BINTI JOHARI |
| 2 | ASMAA' NADHIRAH BINTI KASHFUL ANWAR |
| 3 | NURUL IMAN NASUHA BINTI ISHAK |
| 4 | NUR FATIN ALISHA BINTI RUSLLEE |

## 18. Acknowledgements

This project was developed as part of the CSC649 Artificial Intelligence course at Universiti Teknologi MARA (UiTM).

PaperTrack demonstrates the practical application of hybrid lexical and semantic feature representations for automated research paper track recommendation.
