# --- 1. Imports ---
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score # 注意：评估指标变了！
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns # seaborn 是一个让 matplotlib 更好看的库
from sklearn.metrics import classification_report

plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体

plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# --- 2. Load Data ---
cancer = load_breast_cancer()

# --- 3. Explore Data (Bob's Plan) ---
print("--- 特征 (X - 我们的'题面'): ---")
print(cancer.feature_names)
print(f"\n特征的数量: {len(cancer.feature_names)}")

print("\n--- 目标 (y - 我们的'答案'): ---")
print(cancer.target_names) # 0 和 1 分别代表什么

# 我们的 X 和 y
X = cancer.data
y = cancer.target

# --- 4. Split Data (和昨天一样) ---
# 我们保留 30% 的数据作为“期末考卷” (test_size=0.3)
# random_state=42 确保可复现
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"\n--- 数据分割 ---")
print(f"总样本数: {len(X)}")
print(f"训练集样本数 (X_train): {len(X_train)}")
print(f"测试集样本数 (X_test): {len(X_test)}")


# ---5. **数据预处理：标准化**
# (因为逻辑回归对数据的尺度很敏感，我们“标准化”数据让模型训练得更好) 


scaler = StandardScaler() 

# 关键: .fit_transform() 只在“训练集”上使用
# 1. fit:     scaler 在 X_train 上“学习”所有特征的平均值和标准差
# 2. transform: scaler 用学到的值来“缩放” X_train
X_train = scaler.fit_transform(X_train) 

# 关键: .transform() 只在“测试集”上使用
# 我们用“训练集”的平均值和标准差来“缩放”测试集
# 确保“期末考卷”和“教科书”使用的是“同一套度量衡”
X_test = scaler.transform(X_test) 


# ---6：Processing (处理) - 训练模型
# -------------------------------------------------------------------
# 我们选择“逻辑回归”蓝图
# max_iter=5000 确保算法有足够的时间来“收敛”
model = LogisticRegression(max_iter=5000)

# “学习”发生的地方！
# 用我们“标准化”后的“教科书” (X_train) 和“答案” (y_train)
print("\n--- 正在训练模型... ---")
model.fit(X_train, y_train)
print("--- 模型训练完成 ---")


# -------------------------------------------------------------------
# ---7：Output & Feedback (输出与反馈)
# -------------------------------------------------------------------
# Output (输出)
# 用训练好的模型，在“标准化”后的“期末考卷” (X_test) 上进行预测
y_pred = model.predict(X_test)

# Feedback (反馈)
# 我们比较“标准答案”(y_test) 和“模型的答案”(y_pred)

# 指标1: 准确率 (Accuracy)
# (总共预测了171个样本，答对了多少个？)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- 模型评估 ---")
print(f"准确率 (Accuracy): {accuracy:.4f}")



# 指标2: 混淆矩阵 (Confusion Matrix)
# (我们想知道模型“是如何犯错的”)
# 1. 计算
# 再次比较“标准答案”和“学生答卷”
cm = confusion_matrix(y_test, y_pred)

print("\n--- 混淆矩阵 (Confusion Matrix) ---")
print(cm)


# 2. 可视化 (Bob's Plan)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=cancer.target_names,
            yticklabels=cancer.target_names)
plt.title('Confusion Matrix (混淆矩阵)')
plt.ylabel('Actual (真实标签)')
plt.xlabel('Predicted (模型预测)')
plt.show() # 这会弹出第二个图表窗口


# 指标3: 分类报告 (Precision, Recall, F1-score)
# -------------------------------------------------------------------
# 我们再次传入“标准答案”和“学生答卷”
# 并告诉它 0 和 1 对应的标签名
report = classification_report(y_test, y_pred, target_names=cancer.target_names)

print("\n--- 分类报告 (Classification Report) ---")
print(report)