import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 设置随机种子，保证每次运行结果一致
np.random.seed(42)

print("正在加载数据...")
# 1. 读取数据
train = pd.read_csv('titanic_student_train_polluted.csv')
test = pd.read_csv('titanic_student_test_polluted.csv')

# 2. 临时合并，方便统一处理
train_len = len(train)
df = pd.concat([train, test], axis=0, ignore_index=True)

# 3. 处理 "Sex" 列
df['Sex'] = df['Sex'].str.lower().str.strip()
df['Sex'] = df['Sex'].apply(lambda x: 0 if x in ['female', 'woman', 'f'] else 1)

# 4. 处理 "Embarked" 列（修复报错1：先填补缺失值，再处理）
df['Embarked'] = df['Embarked'].str.lower().str.strip()
df['Embarked'].fillna('s', inplace=True)
df['Embarked'] = df['Embarked'].apply(lambda x: 0 if str(x).startswith('s') else (1 if str(x).startswith('c') else 2))

# 5. 处理 "Pclass" 列
df['Pclass'] = df['Pclass'].replace({'First': 1, 'Second': 2, 'Third': 3})
df.loc[~df['Pclass'].isin([1, 2, 3]), 'Pclass'] = 3

# 6. 处理异常值（注意：这里改用赋值方式，消除警告）
df.loc[df['Age'] > 100, 'Age'] = np.nan
df.loc[df['Age'] < 0, 'Age'] = np.nan
df['Age'] = df['Age'].fillna(df['Age'].median())

df.loc[df['Fare'] > 500, 'Fare'] = np.nan
df.loc[df['Fare'] < 0, 'Fare'] = np.nan
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

df.loc[df['SibSp'] > 10, 'SibSp'] = 0
df.loc[df['Parch'] > 10, 'Parch'] = 0

# 7. 删除无用列
df = df.drop(columns=['Cabin'])

# 8. 拆分回训练集和测试集
train_clean = df.iloc[:train_len, :].copy()
test_clean = df.iloc[train_len:, :].copy()

# 9. 提取特征和标签（修复报错2：强制对齐特征列）
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
X_train = train_clean[features].values
y_train = train_clean['Survived'].values.reshape(-1, 1)
X_test = test_clean[features].values

# 10. 标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 添加偏置项（全1列）
X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
print("数据清洗与特征工程完成！")

# 定义 Sigmoid 和 Loss
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_loss(y_true, y_pred):
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

n_features = X_train.shape[1]
lr = 0.1
epochs = 200

# --- 1. BGD ---
w_bgd = np.zeros((n_features, 1))
loss_bgd = []
for i in range(epochs):
    z = np.dot(X_train, w_bgd)
    y_pred = sigmoid(z)
    loss_bgd.append(compute_loss(y_train, y_pred))
    gradient = np.dot(X_train.T, (y_pred - y_train)) / len(y_train)
    w_bgd -= lr * gradient

# --- 2. SGD ---
w_sgd = np.zeros((n_features, 1))
loss_sgd = []
for i in range(epochs):
    indices = np.random.permutation(len(X_train))
    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]
    for j in range(len(X_train)):
        xi = X_shuffled[j:j+1]
        yi = y_shuffled[j:j+1]
        y_pred = sigmoid(np.dot(xi, w_sgd))
        gradient = np.dot(xi.T, (y_pred - yi))
        w_sgd -= lr * gradient
    y_pred_all = sigmoid(np.dot(X_train, w_sgd))
    loss_sgd.append(compute_loss(y_train, y_pred_all))

# --- 3. Mini-batch GD ---
w_mb = np.zeros((n_features, 1))
loss_mb = []
batch_size = 32
for i in range(epochs):
    indices = np.random.permutation(len(X_train))
    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]
    for j in range(0, len(X_train), batch_size):
        xi = X_shuffled[j:j+batch_size]
        yi = y_shuffled[j:j+batch_size]
        y_pred = sigmoid(np.dot(xi, w_mb))
        gradient = np.dot(xi.T, (y_pred - yi)) / len(xi)
        w_mb -= lr * gradient
    y_pred_all = sigmoid(np.dot(X_train, w_mb))
    loss_mb.append(compute_loss(y_train, y_pred_all))
print("三种梯度下降训练完成！")

# --- 4. 画图（修复报错3：正确记录Loss并画图）---
plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs + 1), loss_bgd, label='BGD', color='blue', linewidth=2)
plt.plot(range(1, epochs + 1), loss_sgd, label='SGD', color='green', alpha=0.7)
plt.plot(range(1, epochs + 1), loss_mb, label='Mini-batch GD (batch_size=32)', color='red', linewidth=2)
plt.title('Loss Curve Comparison of Three Gradient Descent Methods')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('loss_curve.png')  # 强制保存图片
print("曲线图已保存为 loss_curve.png")

# --- 5. 预测并生成提交文件 ---
z_test = np.dot(X_test, w_mb)  # 使用效果最好的 Mini-batch 模型
y_test_prob = sigmoid(z_test)
y_test_pred = (y_test_prob >= 0.5).astype(int)

submission = pd.DataFrame(y_test_pred, columns=['Survived'])
submission.to_csv('submission.txt', index=False, header=False)

print(f"预测完成！已生成 submission.txt，共 {len(submission)} 行")
