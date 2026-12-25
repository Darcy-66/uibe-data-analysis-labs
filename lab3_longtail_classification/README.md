# 实验三：长尾图像分类

## 内容

- `report/lab3_longtail_report.pdf`：实验报告，附录 A 按执行顺序给出 18 个脚本、1398 行完整代码。
- `submission.csv`：378 张测试图的最终预测，字段为 `image_id` 与 `label`。

## 方法要点

- 数据为 378 张训练图、378 张测试图，32×32 RGB，10 类，训练集类别样本数 8 至 100，评价指标为 Macro-F1。
- 迭代路线：像素 + 逻辑回归（v0）→ 类别平衡权重（v1）→ HOG、颜色直方图与缩略图 + RBF-SVM（v2）→ ResNet18 迁移特征与 4 视图 TTA（v3）→ ResNet50（v4）→ ResNet18 与 ResNet50 特征拼接（v5）→ ResNet18、ResNet50、EfficientNet-lite4、Inception-v2 四骨干概率级集成（v6）。
- 评测采用分层 5 折 × 4 次重复交叉验证，测试集未参与模型选择。

## 结果

- 最终模型 Macro-F1 为 0.497（20 折均值，折间标准差 0.077），准确率 0.669。
- 基线 v0 的 Macro-F1 为 0.2350，最终模型相对提升 2.1 倍。
