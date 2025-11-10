# (ml_decision_tree.py)

# 1. 导入必要的库并加载数据
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score  



# 加载数据
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
print("数据加载完毕。")

# 2. 划分训练集和测试集
# 这一步是关键！它会创建 X_train, X_test, y_train, y_test

print("正在划分数据集...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("数据集划分完毕。")


# 3. 训练决策树模型
print("正在训练决策树模型...")

# 实例化
tree_model = DecisionTreeClassifier(random_state=42)


tree_model.fit(X_train, y_train)

print("决策树模型训练完毕。")


# 4. 评估模型并观察“过拟合”

print("正在评估模型...")

# 4.1. 在“训练集”（它看过的考卷）上测试
y_pred_train = tree_model.predict(X_train)
train_accuracy = accuracy_score(y_train, y_pred_train)

# 4.2. 在“测试集”（它没见过的考卷）上测试
y_pred_test = tree_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred_test)

print("\n--- 决策树评估结果 ---")
print(f"训练集准确率 (看过的考卷): {train_accuracy:.4f}")
print(f"测试集准确率 (没见过的考卷): {test_accuracy:.4f}")
