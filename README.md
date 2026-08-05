# BloodMNIST 醫療影像分類 Demo

本專案使用公開的 **BloodMNIST** 血球顯微影像資料集，建立一套八類細胞影像分類流程，涵蓋 OpenCV 影像前處理、TensorFlow 資料管線、資料增強、自建 CNN、測試集評估、混淆矩陣及 Streamlit 展示介面。

> 本專案定位為醫療影像 AI 學習與作品集展示，不是臨床診斷工具，模型輸出不可取代醫師或醫事檢驗人員的專業判讀。

---

## 專案目的

本專案主要展示以下能力：

- 使用 OpenCV 處理不同格式的影像。
- 統一影像大小、通道格式與像素範圍。
- 使用 CLAHE 增強影像局部對比。
- 建立 TensorFlow `tf.data` 資料管線。
- 僅對訓練集套用隨機資料增強。
- 建立多類別 CNN 分類模型。
- 使用 Accuracy、Precision、Recall、F1 評估模型。
- 產生原始及標準化混淆矩陣。
- 分析高信心錯誤分類影像。
- 使用 Streamlit 建立圖片上傳與預測介面。
- 以 GitHub README 說明資料流程、使用方式與模型限制。

---

## 判別八種細胞的用意

BloodMNIST 的任務是將單張、已裁切的血球細胞顯微影像分類為八個類別。不同血球細胞具有不同的免疫、造血或凝血功能，細胞類型的辨識可作為自動化血球分類研究的基礎。

本 Demo 只進行「單顆細胞影像分類」，不包含整張血液抹片的細胞偵測、實際細胞計數、疾病診斷或臨床報告判讀。

| ID | 英文類別 | 中文名稱 | 簡要功能 |
|---:|---|---|---|
| 0 | Basophil | 嗜鹼性球 | 參與過敏及發炎反應 |
| 1 | Eosinophil | 嗜酸性球 | 與寄生蟲防禦、過敏及氣喘反應相關 |
| 2 | Erythroblast | 紅血球母細胞 | 尚未成熟的紅血球前驅細胞 |
| 3 | Immature granulocytes | 未成熟顆粒球 | 尚未成熟的顆粒性白血球 |
| 4 | Lymphocyte | 淋巴球 | 參與抗體、細胞免疫及免疫記憶 |
| 5 | Monocyte | 單核球 | 參與吞噬及清除病原體、死亡細胞 |
| 6 | Neutrophil | 嗜中性球 | 對抗細菌等病原體的重要第一線細胞 |
| 7 | Platelet | 血小板 | 參與止血及血液凝固 |

---

## 資料集

本專案使用 MedMNIST v2 中的 **BloodMNIST 64×64 RGB** 資料。

| 資料項目 | 內容 |
|---|---|
| 影像類型 | 血球細胞顯微影像 |
| 任務 | 八類單標籤分類 |
| 影像尺寸 | 64 × 64 × 3 |
| 總樣本數 | 17,092 |
| 訓練集 | 11,959 |
| 驗證集 | 1,712 |
| 測試集 | 3,421 |
| 資料授權 | CC BY 4.0 |

資料來源：

- MedMNIST 官方網站：https://medmnist.com/
- MedMNIST GitHub：https://github.com/MedMNIST/MedMNIST
- BloodMNIST 64×64 NPZ：https://zenodo.org/records/10519652/files/bloodmnist_64.npz?download=1

本專案保留官方的訓練集、驗證集與測試集切分，不重新混合後切分，以降低資料洩漏風險並維持結果可比較性。

---

## 專案流程

```text
BloodMNIST NPZ
      │
      ├─ train_images / train_labels
      ├─ val_images / val_labels
      └─ test_images / test_labels
      │
      ▼
OpenCV 固定前處理
      ├─ 轉換為 uint8
      ├─ 統一為 RGB 三通道
      ├─ Resize 至 64×64
      ├─ LAB 色彩空間
      ├─ CLAHE 增強亮度通道
      └─ Normalization 至 0～1
      │
      ▼
TensorFlow tf.data
      ├─ Train：Shuffle＋資料增強＋Batch＋Prefetch
      ├─ Validation：固定前處理＋Batch＋Prefetch
      └─ Test：固定前處理＋Batch＋Prefetch
      │
      ▼
自建 CNN
      ├─ Conv2D
      ├─ BatchNormalization
      ├─ ReLU
      ├─ MaxPooling2D
      ├─ Dropout
      ├─ GlobalAveragePooling2D
      └─ Dense Softmax（8 類）
      │
      ▼
模型評估
      ├─ Accuracy
      ├─ Macro Precision
      ├─ Macro Recall
      ├─ Macro F1
      ├─ Weighted F1
      ├─ Classification Report
      ├─ Confusion Matrix
      └─ Misclassified Samples
      │
      ▼
Streamlit 預測展示
```

---

## OpenCV 前處理

固定前處理流程定義於 `src/preprocessing.py`。

### 1. 統一影像型態

`convert_to_uint8()` 將輸入影像轉成 `uint8`，並把像素控制在 0～255。

### 2. 統一 RGB 通道

`ensure_rgb()` 支援：

- 灰階影像 `(H, W)`
- 單通道影像 `(H, W, 1)`
- RGB 影像 `(H, W, 3)`
- RGBA 影像 `(H, W, 4)`

所有影像最後統一為 RGB 三通道。

### 3. 大小標準化

`resize_image()` 將影像統一成 64×64：

- 縮小時使用 `cv2.INTER_AREA`
- 放大時使用 `cv2.INTER_CUBIC`

### 4. CLAHE 局部對比增強

影像先由 RGB 轉為 LAB，只對 L 亮度通道套用 CLAHE，再轉回 RGB，以降低直接修改三個 RGB 通道造成的色偏。

### 5. 像素正規化

將像素由 0～255 轉換至 0～1，輸出型態為 `float32`。

---

## 資料增強

資料增強只套用於訓練集，驗證集與測試集不做隨機變形。

目前包含：

- 水平及垂直翻轉
- 隨機旋轉
- 小幅度水平與垂直平移
- 隨機縮放
- 小幅度亮度調整

血球細胞通常沒有固定上下方向，因此本專案允許水平及垂直翻轉。若改用胸部 X 光、左右眼影像或其他具有固定解剖方向的資料，不應直接沿用相同設定。

---

## CNN 模型架構

```text
Input：64 × 64 × 3
│
├─ Convolution Block 1
│  ├─ Conv2D 32
│  ├─ BatchNormalization
│  ├─ ReLU
│  ├─ Conv2D 32
│  ├─ BatchNormalization
│  ├─ ReLU
│  ├─ MaxPooling2D
│  └─ Dropout 0.10
│
├─ Convolution Block 2
│  ├─ Conv2D 64 × 2
│  ├─ MaxPooling2D
│  └─ Dropout 0.20
│
├─ Convolution Block 3
│  ├─ Conv2D 128 × 2
│  ├─ MaxPooling2D
│  └─ Dropout 0.30
│
├─ GlobalAveragePooling2D
├─ Dense 128
├─ BatchNormalization
├─ ReLU
├─ Dropout 0.40
└─ Dense 8＋Softmax
```

### 模型設定

| 項目 | 設定 |
|---|---|
| Optimizer | Adam |
| Loss | SparseCategoricalCrossentropy |
| Metric | SparseCategoricalAccuracy |
| 初始學習率 | 0.001 |
| Batch size | 32 |
| 最大 Epoch | 40 |
| 模型選擇依據 | Validation Loss |

### Callbacks

- `ModelCheckpoint`：儲存驗證損失最低的模型。
- `EarlyStopping`：驗證損失長時間沒有改善時停止訓練。
- `ReduceLROnPlateau`：驗證損失停滯時降低學習率。
- `TerminateOnNaN`：損失出現 NaN 時停止訓練。

---

## 評估指標

本專案使用以下指標評估測試集：

| 指標 | 用途 |
|---|---|
| Accuracy | 所有測試影像中預測正確的比例 |
| Precision | 被模型預測為某類的影像中，實際屬於該類的比例 |
| Recall | 實際屬於某類的影像中，被模型正確找出的比例 |
| F1-score | Precision 與 Recall 的調和平均 |
| Macro F1 | 每個類別等權重平均，適合觀察少數類別表現 |
| Weighted F1 | 按各類別樣本數加權平均 |
| Confusion Matrix | 檢查各類細胞之間的誤判方向 |

---

## 模型結果

請先完成正式訓練，再執行：

```bash
python evaluate.py
```

接著將 `outputs/metrics/cnn_test_summary.csv` 的結果填入下表。

| 指標 | 測試結果 |
|---|---:|
| Test Loss | 待正式訓練後填入 |
| Accuracy | 待正式訓練後填入 |
| Macro Precision | 待正式訓練後填入 |
| Macro Recall | 待正式訓練後填入 |
| Macro F1 | 待正式訓練後填入 |
| Weighted F1 | 待正式訓練後填入 |

> `EPOCHS = 2` 僅適合測試程式流程，不應作為作品集的最終模型結果。正式版本建議設為 `EPOCHS = 40`，並由 Early Stopping 決定實際停止時間。

---

## 專案結構

```text
medical_image_demo/
│
├─ app.py
├─ train.py
├─ evaluate.py
├─ README.md
├─ requirements.txt
│
├─ data/
│  └─ raw/
│     └─ bloodmnist_64.npz
│
├─ models/
│  ├─ best_cnn.keras
│  └─ final_cnn.keras
│
├─ outputs/
│  ├─ figures/
│  │  ├─ bloodmnist_class_samples.png
│  │  ├─ preprocessing_comparison.png
│  │  ├─ data_augmentation_samples.png
│  │  ├─ cnn_training_curves.png
│  │  ├─ cnn_confusion_matrix.png
│  │  ├─ cnn_normalized_confusion_matrix.png
│  │  └─ cnn_misclassified_samples.png
│  │
│  └─ metrics/
│     ├─ cnn_model_summary.txt
│     ├─ cnn_training_history.csv
│     ├─ cnn_test_summary.csv
│     ├─ cnn_per_class_metrics.csv
│     ├─ cnn_classification_report.txt
│     └─ cnn_test_predictions.csv
│
├─ scripts/
│  ├─ download_and_inspect.py
│  ├─ test_preprocessing.py
│  └─ test_data_pipeline.py
│
└─ src/
   ├─ __init__.py
   ├─ config.py
   ├─ data_loader.py
   ├─ preprocessing.py
   └─ model.py
```

大型資料與模型檔案建議加入 `.gitignore`，不要直接上傳至 GitHub，或改用 Git LFS 管理。

---

## 環境需求

建議環境：

- 64 位元作業系統
- Python 3.11
- pip
- TensorFlow 2
- RAM 8 GB 以上，16 GB 較適合
- GPU 非必要，CPU 也可以完成此 Demo

Windows 原生環境使用 TensorFlow 2.11 以上時，官方 GPU 支援需透過 WSL2；若直接使用 Windows 原生 Python，通常會以 CPU 執行。

---

## 安裝方式

### 1. 複製專案

```bash
git clone <你的 GitHub 專案網址>
cd medical_image_demo
```

### 2. 建立 Conda 環境

```bash
conda create -n medical-image-demo python=3.11 -y
conda activate medical-image-demo
```

也可以使用 Python venv：

```bash
python -m venv .venv
```

Windows 啟用：

```bash
.venv\Scripts\activate
```

macOS 或 Linux 啟用：

```bash
source .venv/bin/activate
```

### 3. 更新 pip

```bash
python -m pip install --upgrade pip
```

### 4. 安裝套件

```bash
pip install -r requirements.txt
```

### 5. 確認環境

```bash
python -c "import tensorflow as tf; import cv2; import sklearn; import streamlit; print('TensorFlow:', tf.__version__); print('OpenCV:', cv2.__version__)"
```

---

## 執行方式

所有指令都應在專案根目錄執行。

### 1. 下載及檢查資料集

```bash
python scripts/download_and_inspect.py
```

預期產生：

```text
data/raw/bloodmnist_64.npz
outputs/figures/bloodmnist_class_samples.png
outputs/figures/train_class_distribution.csv
```

### 2. 測試 OpenCV 前處理

```bash
python scripts/test_preprocessing.py
```

預期產生：

```text
outputs/figures/preprocessing_comparison.png
```

### 3. 測試 TensorFlow 資料管線

```bash
python scripts/test_data_pipeline.py
```

預期產生：

```text
outputs/figures/data_augmentation_samples.png
```

### 4. 訓練 CNN

正式訓練前，確認 `src/config.py`：

```python
EPOCHS = 40
```

執行：

```bash
python train.py
```

主要輸出：

```text
models/best_cnn.keras
models/final_cnn.keras
outputs/figures/cnn_training_curves.png
outputs/metrics/cnn_training_history.csv
outputs/metrics/cnn_model_summary.txt
```

### 5. 評估測試集

```bash
python evaluate.py
```

主要輸出：

```text
outputs/metrics/cnn_test_summary.csv
outputs/metrics/cnn_per_class_metrics.csv
outputs/metrics/cnn_classification_report.txt
outputs/metrics/cnn_test_predictions.csv
outputs/figures/cnn_confusion_matrix.png
outputs/figures/cnn_normalized_confusion_matrix.png
outputs/figures/cnn_misclassified_samples.png
```

### 6. 啟動 Streamlit

完成 `app.py` 後執行：

```bash
streamlit run app.py
```

Streamlit 預計提供：

- 上傳 JPG、JPEG 或 PNG 圖片。
- 顯示原始圖片。
- 顯示 OpenCV 前處理結果。
- 顯示預測細胞類別。
- 顯示最高預測機率。
- 顯示八個類別的機率排序。
- 顯示「僅供學習展示，不作為醫療診斷」警語。

---

## 目前進度

- [x] 專案環境與資料夾結構
- [x] BloodMNIST 資料下載與檢查
- [x] OpenCV 影像前處理
- [x] TensorFlow 資料管線
- [x] 訓練集資料增強
- [x] 自建 CNN 模型
- [x] Early Stopping 與最佳模型儲存
- [x] Accuracy、Precision、Recall、F1
- [x] 混淆矩陣與錯誤分類分析
- [ ] ResNet50 遷移學習
- [ ] CNN 與 ResNet50 比較
- [ ] Streamlit 預測介面
- [ ] 部署 Streamlit Community Cloud

---

## 模型限制

1. **不是疾病診斷模型**  
   模型只分類八種細胞影像，不能直接診斷感染、白血病、貧血或其他疾病。

2. **輸入是已裁切的單顆細胞**  
   模型不能直接處理完整血液抹片，也不能自行找出細胞位置。

3. **資料來源差異**  
   不同醫院、顯微鏡、染色方法、曝光及相機設備可能造成資料分布差異。

4. **影像解析度較低**  
   64×64 適合快速實驗，但可能遺失細胞核、顆粒及邊界的細微特徵。

5. **CLAHE 不一定提高準確率**  
   CLAHE 可能增強局部細節，也可能放大雜訊或改變與分類有關的顏色特徵，需要透過實驗比較。

6. **類別不平衡**  
   Accuracy 可能受到樣本較多的類別影響，因此需同時觀察 Macro F1、各類別 Recall 與混淆矩陣。

7. **Softmax 機率不是臨床可信度**  
   模型輸出的最高機率只表示模型在目前八類中的相對偏好，不代表醫療診斷可信度。

8. **未包含外部驗證**  
   測試資料仍來自相同資料集來源。真正部署前需要不同機構、設備及族群的外部資料驗證。

---

## 可延伸方向

- 建立 ResNet50 遷移學習版本。
- 比較有無 CLAHE 的模型差異。
- 比較不同資料增強強度。
- 使用 class weight 處理類別不平衡。
- 加入 Grad-CAM 解釋模型關注區域。
- 加入不確定性門檻，低信心圖片交由人工複核。
- 加入完整血液抹片的細胞偵測模型。
- 使用 Docker 建立可重現環境。
- 部署至 Streamlit Community Cloud。
- 導出 TensorFlow Lite 或 ONNX 模型。

---

## 資料與醫療聲明

BloodMNIST 原始說明指出，其資料來自沒有感染、血液疾病或腫瘤疾病且採血時未接受藥物治療者的正常個別細胞影像。因此，本資料集主要適合作為標準化影像分類基準，不代表各種疾病狀態。

本專案僅供：

- 程式設計學習
- 深度學習研究
- 醫療影像分類流程展示
- 個人作品集展示

不得將模型輸出直接用於：

- 疾病診斷
- 治療決策
- 用藥建議
- 臨床報告
- 取代醫療專業人員判讀

---

## 資料授權與引用

BloodMNIST／MedMNIST 資料採用 **CC BY 4.0**。使用資料時應保留來源與研究引用。

建議引用：

```bibtex
@article{yang2023medmnist,
  title={MedMNIST v2-A large-scale lightweight benchmark for 2D and 3D biomedical image classification},
  author={Yang, Jiancheng and Shi, Rui and Wei, Donglai and Liu, Zequan and Zhao, Lin and Ke, Bilian and Pfister, Hanspeter and Ni, Bingbing},
  journal={Scientific Data},
  year={2023}
}
```

```bibtex
@inproceedings{yang2021medmnist,
  title={MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis},
  author={Yang, Jiancheng and Shi, Rui and Ni, Bingbing},
  booktitle={IEEE International Symposium on Biomedical Imaging},
  year={2021}
}
```

---

## 專案授權

本儲存庫中的自行撰寫程式碼可依專案作者選擇的授權條款發布，例如 MIT License。

資料集本身不隨程式碼重新授權，仍應遵守 MedMNIST／BloodMNIST 的 CC BY 4.0 授權及引用要求。
