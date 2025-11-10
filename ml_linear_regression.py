import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


# 1. Load Data
data = {
    'YearsExperience': [1.1, 1.3, 1.5, 2.0, 2.2, 2.9, 3.0, 3.2, 3.2, 3.7],
    'Salary': [39343.0, 46205.0, 37731.0, 43525.0, 39891.0, 56642.0, 60150.0, 54445.0, 64445.0, 57189.0]
}
df = pd.DataFrame(data)

# 2. Define Features (X) and Target (y)
# X 是“题面”（我们的“因”）
# y 是“答案”（我们的“果”）
X = df[['YearsExperience']] # X必须是2D的（DataFrame）
y = df['Salary']            # y可以是1D的（Series）

# 3. Split Data
# 关键一步：将数据分为“教科书”和“期末考卷”
# test_size=0.2 意味着 20% 的数据留作“期末考卷”
# random_state=42 确保我们每次分割的结果都一样，便于复现实验
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 4. Create Model Instance (Processing)
# 我们从“蓝图”(LinearRegression) 创建一个“实例”
model = LinearRegression()

# 5. Train the Model (Processing)
# 这是“学习”发生的地方！
# 我们把“教科书”（训练集）喂给模型
print("--- 正在训练模型... ---")
print(X_train)
print(y_train)
model.fit(X_train, y_train)

print("--- 模型训练完成 ---")

#Test
# 第4步：Output (输出) - 进行预测
# -------------------------------------------------------------------
# 我们使用训练好的模型 (model)，
# 把它“从未见过”的期末考题 (X_test) 交给它。
# 它会给出它的预测答案 (y_pred)。
print("--- 正在进行预测... ---")
y_pred = model.predict(X_test)

# -------------------------------------------------------------------
# 第5步：Feedback (反馈) - 评估模型
# 我们调用“评估函数”（阅卷老师）
# 比较“标准答案”(y_test) 和“模型的答案”(y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- 模型评估 ---")

print(f"R2 分数 (越接近1越好): {r2:.4f}")


# 6. 可视化
plt.figure(figsize=(10, 6))

# 画出“测试集”的真实数据点（蓝色散点）
plt.scatter(X_test, y_test, color='blue', label='Actual Salary')

# 画出我们模型预测的“直线”（红色直线）
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Salary Line')

plt.title('Salary vs Experience (Test Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.grid(True)
plt.show() 