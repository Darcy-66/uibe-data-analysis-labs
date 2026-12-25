# 实验一：Titanic 数据处理与逻辑回归

## 内容

- `titanic_analysis.py`：数据清洗、特征标准化、三种梯度下降的逻辑回归实现、损失曲线绘制与提交文件生成。
- `data/`：课程下发的污染训练集（445 行，含 `Survived`）与污染测试集（446 行）。
- `outputs/loss_curve.png`：BGD、SGD、mini-batch GD 的 200 轮训练集损失曲线。
- `outputs/submission.txt`：446 行预测结果，每行一个 0/1 类别，无表头，与 `submit_sample.txt` 的格式一致。

## 运行

```bash
cd lab1_titanic_logistic_regression
python titanic_analysis.py
```

脚本读取当前目录下的 `titanic_student_train_polluted.csv` 与 `titanic_student_test_polluted.csv`，运行时请先复制或移动 `data/` 下的两份文件到脚本同目录。

## 配置

- 特征：`Pclass`、`Sex`、`Age`、`SibSp`、`Parch`、`Fare`、`Embarked`，加偏置项共 8 维参数。
- 学习率 0.1，训练 200 轮，mini-batch 大小 32，随机种子 42。
- 提交结果采用 mini-batch GD 的权重，判定阈值 0.5。

## 结果

- mini-batch GD 测试集准确率 79.60%（355/446），精确率 76.67%，召回率 67.25%，F1 为 0.7165。
- BGD 测试集准确率 79.37%，SGD 测试集准确率 79.15%。
