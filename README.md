# Credit Card Transactions Fraud Detection

**CS345 Practical Machine Learning — Final Project, Semester 1/2569**


Pre-authorization fraud scoring for credit card transactions: given a transaction at the moment it asks for approval, estimate how likely it is to be fraud, using **only information known at that instant** (the transaction itself, the card/customer snapshot, and the card's *earlier* transactions).

## Highlights

- **Data:** [Financial Transactions Dataset: Analytics (Kaggle, CaixaBank Tech)](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) — 13,305,915 transactions (Jan 2010 – Oct 2019), 8,914,963 labeled, fraud rate ≈ 0.15%.
- **No leakage by design:** per-feature *Feature Dictionary* (38 features), behavioral features computed from the past only and **tested in code** on 7 cards, snapshot features ablated.
- **Time-based split:** Train 2010–2017 / Validation 2018 / Test Jan–Oct 2019. Every choice (features, imbalance handling, hyperparameters, threshold) is made on Validation; Test is used once.
- **Model:** LightGBM (defaults) + Undersampling 1:10 + 38 features, cost-based threshold **0.42** (review cost assumed at \$5 per flagged item).
- **Main finding:** fraud moved from *online* (84% of Train fraud) to *foreign merchants* (100% of Test fraud) — a strong **concept drift**.

## Results (Test, 2019)

| | PR-AUC | Precision | Recall | Total cost (\$5 review) |
|---|---|---|---|---|
| No model | – | – | 0 | \$128,356 |
| Rule: "foreign merchant = fraud" | 0.205 | 0.205 | 1.000 | \$33,150 |
| **LightGBM @ 0.42 (final)** | **0.323** | 0.203 | 0.661 | \$55,634 (−57% vs. no model) |
| *Post-hoc: retrained on 2010–2018* | *0.649* | *0.224* | *0.931* | *\$33,562* |

95% bootstrap CIs, error analysis, cost sensitivity (\$1 / \$5 / \$20) and limitations are in the notebooks (Part 7–8) and the report. The model ranks risk significantly better than the rule (PR-AUC +0.118, CI +0.095 to +0.144), but at a \$5 review cost the simple rule is cheaper because all 2019 fraud happened at foreign merchants. The post-hoc row was produced after seeing Test and is supporting evidence for regular retraining, not a main result.

## Repository layout

```
credit-card-transaction-fraud-detection/
├── README.md                  
├── requirements.txt           
├── .gitignore
├── report/
│   ├── Report_EN.pdf   # Project report (English)
│   └── Report_TH.pdf   # Project report (Thai)
└── src/
    ├── Part_1_Setup_and_Data_Loading.ipynb
    ├── Part_2_Exploratory_Data_Analysis.ipynb
    ├── Part_3_Feature_Engineering.ipynb
    ├── Part_4_Time_based_Split.ipynb
    ├── Part_5_Baseline_Models_and_Cost_Matrix.ipynb
    ├── Part_6_Model_Improvement_Experiments.ipynb
    ├── Part_7_Final_Evaluation.ipynb
    ├── Part_8_Error_Analysis_and_Summary.ipynb
    └── main.ipynb  # all 8 parts in one runnable notebook
runnable notebook
```

## Notebooks

| Part | Notebook | What it does |
|---|---|---|
| 1 | `Part_1_Setup_and_Data_Loading` | Config, download via `kagglehub`, load tables, validate many-to-one joins |
| 2 | `Part_2_Exploratory_Data_Analysis` | Missing values, fraud rate by year / channel / error / amount / hour / location, snapshot leakage check |
| 3 | `Part_3_Feature_Engineering` | 38 features, behavioral-feature leakage tests, Feature Dictionary, Parquet checkpoint |
| 4 | `Part_4_Time_based_Split` | Train / Validation / Test split, undersampled training set, drift check |
| 5 | `Part_5_Baseline_Models_and_Cost_Matrix` | Cost matrix assumptions; rule baseline, Logistic Regression, Random Forest, LightGBM |
| 6 | `Part_6_Model_Improvement_Experiments` | E1 features + ablation, E2 imbalance, E3 tuning, E3.4 sampling variability, E4 cost-based threshold |
| 7 | `Part_7_Final_Evaluation` | One-shot Test evaluation, cost sensitivity, bootstrap confidence intervals |
| 8 | `Part_8_Error_Analysis_and_Summary` | Concept drift on Test, error analysis, feature importance, post-hoc retraining, project summary |

Each notebook keeps its saved outputs, has English code comments, and bilingual (Thai / English) markdown.

## How to run

1. Install dependencies: `pip install -r requirements.txt`.
2. Set up Kaggle access for `kagglehub` (e.g. `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables, or Colab secrets). The raw data is **not** stored in this repo.
3. Easiest: open `src/main.ipynb` (Colab recommended — the transactions file is ~1.2 GB) and use **Run all**. All randomness is fixed with `RANDOM_STATE = 42`.
4. The `Part_*` notebooks are the same code split by section for reading and review. They share in-memory variables, so run Parts 1 → N in order in the same kernel. Part 3 writes a Parquet checkpoint (section 3.6) that lets you resume after a restart (section 3.7).


## References

1. [Financial Transactions Dataset: Analytics (Kaggle)](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets)
2. Saito & Rehmsmeier, [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432), PLOS ONE, 2015.


# Credit Card Transactions Fraud Detection

**CS345 Practical Machine Learning — Final Project ภาคการศึกษาที่ 1/2569**


โครงงานให้คะแนนความเสี่ยง Fraud ของธุรกรรมบัตรเครดิต **ก่อนอนุมัติ (Pre-authorization)** โดยใช้เฉพาะข้อมูลที่รู้ได้ ณ วินาทีที่ธุรกรรมเข้ามา (ตัวธุรกรรมเอง ข้อมูลบัตร/ลูกค้า และธุรกรรม *ก่อนหน้า* ของบัตรเดียวกัน)

## ภาพรวม

- **ข้อมูล:** [Financial Transactions Dataset: Analytics (Kaggle, CaixaBank Tech)](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) — 13,305,915 ธุรกรรม (ม.ค. 2010 – ต.ค. 2019) มี Label 8,914,963 รายการ อัตรา Fraud ≈ 0.15%
- **ป้องกัน Leakage ตั้งแต่การออกแบบ:** มี Feature Dictionary รายตัว (38 Feature), Behavioral Features คำนวณจากอดีตเท่านั้นและ **ทดสอบด้วยโค้ด** กับ 7 บัตร, และทำ Ablation ให้ Feature กลุ่ม Snapshot
- **แบ่งข้อมูลตามเวลา:** Train 2010–2017 / Validation 2018 / Test ม.ค.–ต.ค. 2019 ทุกการตัดสินใจ (Feature, วิธีจัดการ Imbalance, Hyperparameter, Threshold) ทำบน Validation และใช้ Test ครั้งเดียว
- **โมเดล:** LightGBM (ค่าเริ่มต้น) + Undersampling 1:10 + Feature 38 ตัว เลือก Threshold ตามต้นทุนที่ **0.42** (สมมติค่าตรวจสอบ \$5 ต่อรายการที่ทัก)
- **ข้อค้นพบหลัก:** Fraud เปลี่ยนจาก *Online* (84% ของ Fraud ใน Train) ไปเป็น *ร้านต่างประเทศ* (100% ของ Fraud ใน Test) เป็น **Concept Drift** ที่รุนแรง

## ผลลัพธ์ (Test ปี 2019)

| | PR-AUC | Precision | Recall | ต้นทุนรวม (ค่าตรวจสอบ \$5) |
|---|---|---|---|---|
| ไม่ใช้โมเดล | – | – | 0 | \$128,356 |
| กฎ "ร้านต่างประเทศ = Fraud" | 0.205 | 0.205 | 1.000 | \$33,150 |
| **LightGBM @ 0.42 (โมเดลสุดท้าย)** | **0.323** | 0.203 | 0.661 | \$55,634 (ลดลง 57% จากไม่ใช้โมเดล) |
| *Post-hoc: ฝึกใหม่ด้วยข้อมูล 2010–2018* | *0.649* | *0.224* | *0.931* | *\$33,562* |

ช่วงความเชื่อมั่น 95% (Bootstrap), การวิเคราะห์ข้อผิดพลาด, Cost Sensitivity (\$1 / \$5 / \$20) และข้อจำกัด อยู่ใน Notebook (Part 7–8) และรายงาน โมเดลจัดอันดับความเสี่ยงได้ดีกว่ากฎอย่างมีนัยสำคัญ (PR-AUC +0.118, CI +0.095 ถึง +0.144) แต่ที่ค่าตรวจสอบ \$5 กฎง่าย ๆ มีต้นทุนต่ำกว่า เพราะ Fraud ปี 2019 เกิดที่ร้านต่างประเทศทั้งหมด ส่วนแถว Post-hoc ทำหลังเห็นผล Test จึงเป็นหลักฐานสนับสนุนการ Retrain สม่ำเสมอ ไม่ใช่ผลหลัก

## โครงสร้าง Repository

```
credit-card-transaction-fraud-detection/
├── README.md                  
├── requirements.txt          
├── .gitignore
├── report/
│   └── Report_EN.pdf   # รายงานโครงงาน (ภาษาอังกฤษ)
│   └── Report_TH.pdf   # รายงานโครงงาน (ภาษาไทย)
└── src/
    ├── Part_1_Setup_and_Data_Loading.ipynb
    ├── Part_2_Exploratory_Data_Analysis.ipynb
    ├── Part_3_Feature_Engineering.ipynb
    ├── Part_4_Time_based_Split.ipynb
    ├── Part_5_Baseline_Models_and_Cost_Matrix.ipynb
    ├── Part_6_Model_Improvement_Experiments.ipynb
    ├── Part_7_Final_Evaluation.ipynb
    ├── Part_8_Error_Analysis_and_Summary.ipynb
    └── main.ipynb  # รวมทั้ง 8 Part ในไฟล์เดียว รันได้ทันที
```

## Notebook แต่ละ Part

| Part | Notebook | ทำอะไร |
|---|---|---|
| 1 | `Part_1_Setup_and_Data_Loading` | ตั้งค่า, ดาวน์โหลดด้วย `kagglehub`, โหลดตาราง, ตรวจการ Join แบบ many-to-one |
| 2 | `Part_2_Exploratory_Data_Analysis` | Missing, อัตรา Fraud ตามปี / ช่องทาง / error / ยอดเงิน / ชั่วโมง / ตำแหน่งร้าน, ตรวจ Leakage ของข้อมูล Snapshot |
| 3 | `Part_3_Feature_Engineering` | Feature 38 ตัว, ทดสอบ Leakage ของ Behavioral Features, Feature Dictionary, Parquet checkpoint |
| 4 | `Part_4_Time_based_Split` | แบ่ง Train / Validation / Test, ชุดฝึกแบบ Undersample, ตรวจ Drift |
| 5 | `Part_5_Baseline_Models_and_Cost_Matrix` | สมมติฐาน Cost Matrix; กฎอ้างอิง, Logistic Regression, Random Forest, LightGBM |
| 6 | `Part_6_Model_Improvement_Experiments` | E1 Feature + Ablation, E2 Imbalance, E3 Tuning, E3.4 ความแกว่งจากการสุ่ม, E4 Threshold ตามต้นทุน |
| 7 | `Part_7_Final_Evaluation` | ประเมินบน Test ครั้งเดียว, Cost Sensitivity, Bootstrap Confidence Interval |
| 8 | `Part_8_Error_Analysis_and_Summary` | Concept Drift บน Test, Error Analysis, Feature Importance, Post-hoc, สรุปโปรเจค |

ทุก Notebook เก็บผลลัพธ์ที่รันไว้แล้ว คอมเมนต์โค้ดเป็นภาษาอังกฤษ และ Markdown เป็นสองภาษา (ไทย / อังกฤษ)

## วิธีรัน

1. ติดตั้ง dependencies: `pip install -r requirements.txt`
2. ตั้งค่า Kaggle ให้ `kagglehub` ใช้ได้ (เช่น ตัวแปร `KAGGLE_USERNAME` / `KAGGLE_KEY` หรือ Colab secrets) ข้อมูลดิบ **ไม่ได้เก็บใน repo นี้**
3. วิธีง่ายสุด: เปิด `src/main.ipynb` (แนะนำ Colab เพราะไฟล์ธุรกรรมใหญ่ ~1.2 GB) แล้วกด **Run all** การสุ่มทั้งหมดล็อกด้วย `RANDOM_STATE = 42`
4. ไฟล์ `Part_*` คือโค้ดเดียวกันที่แยกตามหัวข้อเพื่อให้อ่านและตรวจง่าย แต่ใช้ตัวแปรร่วมกันในหน่วยความจำ จึงต้องรัน Part 1 → N ตามลำดับใน kernel เดียวกัน Part 3 เขียน Parquet checkpoint (ข้อ 3.6) ไว้ให้โหลดต่อหลัง Restart ได้ (ข้อ 3.7)

## อ้างอิง

1. [Financial Transactions Dataset: Analytics (Kaggle)](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets)
2. Saito & Rehmsmeier, [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432), PLOS ONE, 2015

