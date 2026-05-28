# 🤖 Content-Based AI Recommendation Engine

### 📌 DecodeLabs Industrial Training Kit — Project 3 (Personalization Milestone)
Welcome to my submission for Project 3 under the DecodeLabs AI Engineering track. This project demonstrates a production-grade implementation of a **Content-Based Filtering Recommendation Engine**. Built using the structured **IPO (Input-Process-Output) Framework**, this system mitigates "Choice Overload" by matching dynamic user interest profiles with item attributes using advanced vector space modeling.

---

## 🎯 Project Overview & Objectives
The core objective of this milestone is to move past elementary rule-based systems or primitive binary keyword matching. This repository implements text feature extraction that captures semantic relevance, allowing a machine to understand user intent with absolute precision.

### ⚙️ The IPO Architecture Implemented:
1. **INPUT LAYER (`src/data_loader.py`)**: Establishes the core content repository with rich descriptive metadata attributes, ensuring that user features and item tags map to an identical system vocabulary space.
2. **PROCESS LAYER (`src/recommendation_sys.py`)**: Transforms unstructured text into numerical feature matrices using **TF-IDF Vectorization** and computes linear proximity weights using **Cosine Similarity**.
3. **OUTPUT LAYER (`app.py`)**: Renders a state-of-the-art interactive web dashboard that displays real-time recommendations, similarity metrics, and vocabulary diagnostics.

---

## 🔬 Core Mathematical Breakthrough: Beyond Binary Overlap
Standard keyword matching systems often rely on binary flags (1 for presence, 0 for absence) or simple Jaccard overlap ratios. However, binary vectors treat high-frequency generic stop-words (like *and, code, with, system*) exactly the same as highly specific descriptive keywords (like *tensors-optimization, neural-networks*).

To solve this, this engine deploys:
* **TF-IDF (Term Frequency-Inverse Document Frequency)**: Automatically penalizes generic high-frequency words across the corpus while heavily rewarding unique, descriptive tags.
* **Cosine Proximity Weight**: Computes the angular cosine distance between the dynamic user query vector ($A$) and the static item document vectors ($B$):

$$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

---
<img width="1833" height="814" alt="image" src="https://github.com/user-attachments/assets/20f01461-c812-48dd-9ad9-79417473e2b7" />
<img width="1860" height="877" alt="image" src="https://github.com/user-attachments/assets/ac3701b1-976b-41aa-90c7-44754386946b" />
<img width="1866" height="833" alt="image" src="https://github.com/user-attachments/assets/a203e1c7-3feb-46f6-affa-336f5026c484" />
