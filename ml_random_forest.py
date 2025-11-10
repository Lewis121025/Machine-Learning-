from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
# 我们现在导入 RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score
import numpy as np

# 加载数据
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
print("数据加载完毕。")

# 2. 划分训练集和测试集
print("正在划分数据集...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("数据集划分完毕。")


# 3. 训练随机森林模型
print("正在训练随机森林模型...")

# 实例化
# n_estimators=100 意味着我们将构建100棵树
forest_model = RandomForestClassifier(n_estimators=100, random_state=42)

# 训练 (过程和之前完全一样)
forest_model.fit(X_train, y_train)

print("随机森林模型训练完毕。")


# 4. 评估随机森林模型
print("正在评估模型...")

# 4.1. 在“训练集”上测试
y_pred_train_forest = forest_model.predict(X_train)
train_accuracy_forest = accuracy_score(y_train, y_pred_train_forest)

# 4.2. 在“测试集”上测试
y_pred_test_forest = forest_model.predict(X_test)
test_accuracy_forest = accuracy_score(y_test, y_pred_test_forest)

print("\n--- 随机森林评估结果 ---")
print(f"训练集准确率: {train_accuracy_forest:.4f}")
print(f"测试集准确率: {test_accuracy_forest:.4f}")


# 5. 特征重要性
# 这是“树”模型（尤其是集成模型）的强大功能
# 我们可以“询问”模型，它认为哪些特征对决策最关键

print("\n--- 随机森林认为最重要的特征 ---")

# 从训练好的模型中，提取 .feature_importances_ 属性
importances = forest_model.feature_importances_
# 获取特征的名字
feature_names = cancer.feature_names

# 对重要性进行排序
# np.argsort() 会返回排序后的“索引”
indices = np.argsort(importances)[::-1] # [::-1] 是为了“降序”排列

# 打印最重要的前10个特征
for i in range(10):
    print(f"{i+1}. 特征: {feature_names[indices[i]]} (重要性: {importances[indices[i]]:.4f})")