# CMDB Net: Multimodal De-Biased Fusion Network for Robust Dermatological Diagnosis
Effective clinical decision support in dermatology requires AI systems that reliably integrate multimodal patient data—including clinical metadata and lesion images, while mitigating modal bias that compromises diagnostic fairness and robustness across diverse patient populations. We propose the Case Mining-Based De-Biased Fusion Network (CMDB Net) to systematically address modality bias in multimodal dermatological diagnosis, advancing clinical decision support toward fairness and trustworthiness. CMDB Net combines supervised contrastive learning for robust cross-modal case feature mining with a dual-branch cross-modal attention mechanism regularized by Jensen–Shannon divergence to dynamically balance modality contributions and suppress feature bias. Extensive evaluation on PAD-UFES-20 and Derm7pt datasets demonstrates significant improvements in balanced accuracy (4.0% and 10.6% respectively), indicating enhanced diagnostic fairness for under-represented disease classes. CMDB Net achieves 86.2% accuracy on PAD-UFES-20 while maintaining superior and consistent performance across multiple backbone architectures. By systematically mitigating modal bias, CMDB Net improves both diagnostic accuracy and fairness, providing a trustworthy and task-agnostic framework for clinical decision support deployable in diverse settings, from centralized medical centers to resource-limited clinical environments.

This repository contains the source code, and de-identified sample data for the paper *"CMDB Net: Multimodal De-Biased Fusion Network for Robust Dermatological Diagnosis"*.

---

## 📊 Dataset Access (Full Data)
We used two publicly available dermatological datasets in this study. Please follow the official access procedures below to obtain the complete data:

### 1. PAD-UFES-20 Dataset
- **Official Repository**: https://data.mendeley.com/datasets/zr7vgbcyr2/1
- **Access Method**: Direct download. Click the "Download All 3.35 GB" button on the page to get the full dataset (including `images/` folder and `metadata.csv`).
- **Ethics & Compliance**: This dataset was collected with informed patient consent, approved by the university ethics committee (n° 500002/478) and Plataforma Brasil (n° 4.007.097), with full patient privacy preserved.

### 2. Derm7pt Dataset
- **Official Download Page**: https://derm.cs.sfu.ca/Download.html
- **Access Method**:
  1.  Complete the **password request form** on the download page.
  2.  A username and password will be emailed to you immediately after submission.
  3.  Use the login credentials to access and download the full dataset.
- **License**: This dataset is licensed under **CC BY-NC-ND 4.0 International** (Attribution-NonCommercial-NoDerivatives). For details, see https://creativecommons.org/licenses/by-nc-nd/4.0/

---

## 🧪 Sample Data (For Code Verification Only)
We have uploaded a small set of **fully de-identified sample data** in the `data/` folder:
- ⚠️ **Important Note**: This sample data is for **code demonstration and pipeline verification only**. It is not sufficient for full model training or replication of the paper's results.

---

## 🛠️ Environment Setup
### Requirements
- Python 3.10+
- PyTorch 1.13+

