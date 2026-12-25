# uibe-data-analysis-labs

对外经济贸易大学《数据分析方法》课程四次实验的代码、报告与提交文件汇总。

## 目录结构

```text
uibe-data-analysis-labs/
├── README.md
├── lab1_titanic_logistic_regression/
│   ├── titanic_analysis.py
│   ├── data/
│   │   ├── titanic_student_train_polluted.csv
│   │   └── titanic_student_test_polluted.csv
│   ├── outputs/
│   │   ├── loss_curve.png
│   │   └── submission.txt
│   └── README.md
├── lab2_titanic_knn_nn/
│   ├── report/lab2_titanic_knn_nn_report.pdf
│   └── README.md
├── lab3_longtail_classification/
│   ├── report/lab3_longtail_report.pdf
│   ├── submission.csv
│   └── README.md
└── lab4_oil_temperature/
    ├── report/lab4_oil_temperature_report.docx
    ├── submission.csv
    └── README.md
```

## 四次实验概览

| 实验 | 任务 | 主要结果 | 对应目录 |
| --- | --- | --- | --- |
| 实验一 | Titanic 污染数据清洗与逻辑回归，比较 BGD、SGD、mini-batch GD | 测试集准确率 79.60%（355/446，mini-batch GD） | `lab1_titanic_logistic_regression/` |
| 实验二 | Titanic 数据的 KNN 与手写神经网络 | KNN 最优 k=5，78.92%；神经网络最优学习率 0.01，81.39% | `lab2_titanic_knn_nn/` |
| 实验三 | 32×32 长尾图像分类，按 Macro-F1 评价 | 四骨干概率级集成，Macro-F1 = 0.497（5 折×4 次重复交叉验证） | `lab3_longtail_classification/` |
| 实验四 | 168×6 调度计划预测未来 96 小时变压器油温，按 MAE 评价 | 双向 GRU 编码器与单向 GRU 解码器双模型集成，验证集 MAE = 0.666 ℃ | `lab4_oil_temperature/` |

## 代码与材料说明

- 实验一提供可直接运行的 `titanic_analysis.py`、两份污染数据和运行输出，随机种子为 42。
- 实验二、实验三的完整脚本见各自报告附录：实验二附录 A 含 `preprocess.py`、`knn_numpy.py`、`ann_numpy.py`；实验三附录 A 含 18 个脚本、共 1398 行。
- 实验四报告末尾列有 `code/train.py`、`code/predict.py`、`code/eval.py`、`code/rollout.py` 等文件清单，原始训练目录未随本次材料提供。
- 实验二、三、四的大体量原始数据与中间特征文件未纳入仓库，仅保留提交文件与报告。

## 运行环境

- Python 3.13
- numpy 2.5.4
- pandas 3.0.6
- scikit-learn 1.9.1
- matplotlib 3.11.2
- 实验三使用 ONNX Runtime 做冻结骨干前向推理；实验四使用 PyTorch 训练。
