# BloodMNIST 血球影像 AI 分類系統

![Python](https://img.shields.io/badge/Python-3-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green) ![Accuracy](https://img.shields.io/badge/Test_Accuracy-96.26%25-brightgreen)

> 使用 OpenCV 與自建 CNN，辨識八類血球顯微影像。以 64 × 64 RGB 影像為輸入，建立包含資料處理、模型訓練、測試評估及 Streamlit 展示的端到端流程。本專案為教育與研究用途，非臨床診斷工具。

## 1. 專案成果

以 BloodMNIST 官方切分的 3,421 張測試影像進行評估，正確分類 3,293 張、錯誤分類 128 張。訓練上限設定為 40 epochs，實際訓練 37 epochs；最佳驗證損失出現在第 29 輪。

| 指標 | 測試集結果 |
|---|---:|
| Accuracy | **96.26%** |
| Macro Precision | 96.88% |
| Macro Recall | 95.77% |
| Macro F1-score | **96.29%** |
| Weighted Precision | 96.41% |
| Weighted Recall | 96.26% |
| Weighted F1-score | 96.29% |
| Test Loss | 0.1137 |
| 模型總參數 | 306,280 |
| 可訓練參數 | 305,128 |

相較先前兩輪訓練的歷史結果（Accuracy 78.60%、Macro F1 77.20%），本次分別增加 17.66 與 19.09 個百分點。這是兩次訓練結果的比較，並非多次隨機種子實驗或統計顯著性檢定。

## 2. 資料集

使用 [MedMNIST v2 / BloodMNIST](https://medmnist.com/) 的血球影像資料，採官方資料切分，不混合測試集進行訓練。影像解析度為 64 × 64、RGB 三通道。

| 資料集 | 張數 | 用途 |
|---|---:|---|
| Train | 11,959 | 模型訓練 |
| Validation | 1,712 | 模型選擇、停止條件 |
| Test | 3,421 | 最終績效評估 |
| 合計 | 17,092 | — |

![BloodMNIST samples](outputs/figures/bloodmnist_class_samples.png)

## 3. 技術與流程

```mermaid
flowchart TD
    A[BloodMNIST 64×64 RGB] --> B[OpenCV 前處理與 CLAHE]
    B --> C[官方 Train / Validation / Test 切分]
    C --> D[Train: 隨機資料增強]
    D --> E[TensorFlow tf.data / CNN 訓練]
    C --> F[Validation: 選擇最佳權重]
    E --> F
    F --> G[最佳 Keras 模型]
    G --> H[Test: Accuracy / F1 / 混淆矩陣]
    G --> I[Streamlit 展示介面]
```

- **影像處理：** OpenCV、RGB/LAB 色彩空間轉換、CLAHE 亮度對比增強、尺寸統一、像素正規化。
- **資料增強：** 隨機翻轉、旋轉、平移、縮放與亮度調整；僅對訓練集套用隨機增強。
- **深度學習：** TensorFlow/Keras、Custom CNN、Batch Normalization、ReLU、Dropout、Global Average Pooling。
- **評估：** Scikit-learn、Pandas、NumPy、Matplotlib，產出分類報告、混淆矩陣、逐筆預測及錯誤影像。
- **展示：** 原專案 Streamlit 介面；本次更新未重新驗證介面部署。

![Data augmentation](outputs/figures/data_augmentation_samples.png)

## 4. CNN 模型架構

自建 CNN 包含三個卷積區塊、六層 Conv2D 與兩層 Dense，不使用預訓練模型。每個卷積區塊包含兩組 Conv2D → Batch Normalization → ReLU，接著 MaxPooling 與 Dropout。

| 階段 | 設定 | 輸出形狀（不含 batch） |
|---|---|---|
| Input | RGB | 64 × 64 × 3 |
| Block 1 | Conv2D × 2，32 filters，Pooling，Dropout 0.1 | 32 × 32 × 32 |
| Block 2 | Conv2D × 2，64 filters，Pooling，Dropout 0.2 | 16 × 16 × 64 |
| Block 3 | Conv2D × 2，128 filters，Pooling，Dropout 0.3 | 8 × 8 × 128 |
| GAP | GlobalAveragePooling2D | 128 |
| Dense 1 | 128 units，BN，ReLU，Dropout 0.4 | 128 |
| Dense 2 | 8 units，Softmax | 8 |

卷積層採 3 × 3 kernel、stride 1、same padding、He Normal 初始化，且 `use_bias=False`；第一個 Dense 同樣不使用 bias，最終分類 Dense 使用 bias。MaxPooling 為 2 × 2、stride 2。GAP 將 8,192 個特徵值壓縮至 128 維，減少全連接層參數。

完整結構：[cnn_model_summary.txt](outputs/metrics/cnn_model_summary.txt)。

## 5. 訓練設定與收斂

| 項目 | 設定 |
|---|---|
| Epochs 上限 | 40 |
| 實際訓練輪數 | 37 |
| Batch size | 32 |
| 初始 learning rate | 0.001 |
| Random seed | 42 |
| Optimizer | Adam |
| Loss | Sparse Categorical Crossentropy |
| Metric | Sparse Categorical Accuracy |
| Model selection | Validation Loss |
| Early stopping | 原設定 patience 8、restore best weights |
| 動態學習率 | 原設定 ReduceLROnPlateau |

最佳 validation loss 出現在 epoch 29（0.0966），對應 training accuracy 97.88%、validation accuracy 96.55%；最高 validation accuracy 則出現在 epoch 31（96.96%）。兩者並非同一輪。後期訓練集與驗證集仍有小幅落差，不能據此排除過度擬合。

![Training curves](outputs/figures/cnn_training_curves.png)

完整紀錄：[cnn_training_history.csv](outputs/metrics/cnn_training_history.csv)。

## 6. 各類別分類績效

| ID | Class | Precision | Recall | F1-score | Support |
|---:|---|---:|---:|---:|---:|
| 0 | Basophil | 96.62% | 93.85% | 95.22% | 244 |
| 1 | Eosinophil | 99.67% | 96.79% | 98.21% | 624 |
| 2 | Erythroblast | 99.67% | 97.75% | 98.70% | 311 |
| 3 | Immature granulocytes | 88.20% | 95.51% | 91.71% | 579 |
| 4 | Lymphocyte | 99.57% | 94.24% | 96.83% | 243 |
| 5 | Monocyte | 95.93% | 91.20% | 93.50% | 284 |
| 6 | Neutrophil | 95.41% | 96.85% | 96.13% | 666 |
| 7 | Platelet | 100.00% | 100.00% | 100.00% | 470 |

八個類別 F1-score 均超過 91%；Platelet 在本測試集中的 470 張影像全數正確分類。未成熟顆粒球（Immature granulocytes）的 precision 為 88.20%，仍是重要改善方向。

## 7. 混淆矩陣與錯誤分析

![Confusion matrix](outputs/figures/cnn_confusion_matrix.png)

![Normalized confusion matrix](outputs/figures/cnn_normalized_confusion_matrix.png)

主要誤判包括：Monocyte → Immature granulocytes（24 張）、Immature granulocytes → Neutrophil（21 張）、Neutrophil → Immature granulocytes（16 張）。錯誤樣本的平均最大 Softmax 分數為 72.16%，正確樣本為 96.93%；錯誤樣本中仍有 25 張達到 90% 以上。Softmax 分數不代表經校準的正確機率。

![Misclassified samples](outputs/figures/cnn_misclassified_samples.png)

## 8. 專案結構

```text
medical_image_demo/
├── README.md
├── requirements.txt           # 原專案依賴
├── train.py                   # 原專案訓練入口
├── evaluate.py                # 原專案評估入口
├── app.py                     # 原專案展示入口（本次未重新驗證）
├── scripts/
│   └── download_and_inspect.py
├── src/
│   └── config.py              # 40 epochs 設定；其餘原始碼保留
├── models/
│   ├── best_cnn.keras
│   └── final_cnn.keras
└── outputs/
    ├── figures/               # 訓練曲線、混淆矩陣、影像範例
    └── metrics/               # 分類報告、CSV、模型結構
```

## 9. 安裝與執行

以下使用原 Colab 訓練流程的命令，需在完整原始儲存庫根目錄執行。建議使用虛擬環境及相容的 TensorFlow GPU 環境。

```bash
git clone https://github.com/hfa155057/medical_image_demo.git
cd medical_image_demo
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_and_inspect.py
python train.py
python evaluate.py
```

已取得模型及資料時，可視需要直接執行評估。若原專案 `app.py` 存在並可正常執行，可使用 `streamlit run app.py` 開啟展示介面。介面與依賴版本須依原專案實際內容確認。

亦可使用 [Colab notebook](BloodMNIST_40_Epoch_Colab.ipynb) 於 GPU 執行環境重訓；Notebook 會清除該 Colab 專案中的舊模型及評估輸出後重新生成，請勿用於未備份的成果目錄。

## 10. 成果檔案

- [測試集總體績效](outputs/metrics/cnn_test_summary.csv)
- [各類別績效](outputs/metrics/cnn_per_class_metrics.csv)
- [分類報告](outputs/metrics/cnn_classification_report.txt)
- [逐筆測試預測](outputs/metrics/cnn_test_predictions.csv)
- [混淆矩陣 CSV](outputs/figures/cnn_confusion_matrix.csv)
- [最佳模型](models/best_cnn.keras)

## 11. 限制與後續方向

- 單次訓練結果，尚未進行多隨機種子重複實驗、外部資料集驗證或正式臨床測試。
- 尚未透過同條件比較證實 CLAHE、資料增強、模型架構或運算效率的獨立貢獻。
- 後續可增加消融實驗、ResNet/MobileNet 比較、Grad-CAM、機率校準與低信心人工審核機制；這些不是本次已完成功能。
- 僅供教育、研究與作品集展示，不可用於醫療診斷或治療決策。

## 12. 資料來源與參考

- MedMNIST 官方網站：https://medmnist.com/
- MedMNIST GitHub：https://github.com/MedMNIST/MedMNIST
- Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
- 資料集、原始圖像及原專案程式碼的授權依各來源條款及原儲存庫設定；本次更新不另行指定授權。
