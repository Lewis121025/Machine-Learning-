# --- 1. Imports ---
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler # 标准化
from sklearn.cluster import KMeans             # 我们的新算法
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体

plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# --- 2. Load Data ---
iris = load_iris()
X = iris.data

# (我们假装没有 iris.target，因为这是非监督学习)
print("--- 数据加载完成 ---")
print(f"原始数据 X 的形状: {X.shape}") # (150, 4) -> 150朵花, 4个特征
print(f"特征名称: {iris.feature_names}")

# --- 3. Preprocessing (Standardization) ---
# K-Means 算法是基于“距离”的
# 和“逻辑回归”一样，它对数据的尺度非常敏感
# 我们必须“标准化”数据，让所有4个特征“平权”
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- 数据标准化完成 ---")
print("标准化后的数据 (前5行):")
print(X_scaled[:5])


# 第4步：使用“肘部法则” (Elbow Method) 找到最佳的 K
# -------------------------------------------------------------------
# 我们不知道 K 应该是多少 (2, 3, 4?)
# 我们来测试一系列的 K 值 (从 1 到 10)

print("\n--- 正在计算'肘部法则'的 Inertia... ---")
inertia_list = []  # 存储每个 K 对应的 Inertia (分数)
k_values = range(1, 11) # K = 1, 2, 3, ..., 10

for k in k_values:
    # 1. 针对“每个”K，都创建一个新模型
    # n_init=10 是为了防止 K-Means 陷入“局部最优解”
    # random_state=42 确保可复现
    model_k = KMeans(n_clusters=k, n_init=10, random_state=42)
    
    # 2. 训练模型
    model_k.fit(X_scaled) # 用我们标准化的数据
    
    # 3. 提取“惯性” (分数) 并存储
    inertia_list.append(model_k.inertia_)

# --- 5. 可视化“肘部” ---
print("--- 正在绘制'肘部'图表... ---")
plt.figure(figsize=(10, 6))
plt.plot(k_values, inertia_list, 'bo-') # 'bo-' = 蓝色圆点+实线
plt.title('The Elbow Method (肘部法则)')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Inertia (惯性)')
plt.xticks(k_values)
plt.grid(True)
plt.show() # **这会弹出第一个图表**


# 第6步：用最佳K值(K=3)训练最终模型并可视化
# -------------------------------------------------------------------
# "肘部法则"告诉我们 K=3 最好
best_k = 3

# 1. 创建最终模型
model = KMeans(n_clusters=best_k, n_init=10, random_state=42)

# 2. 训练模型
print(f"\n--- 正在用 K={best_k} 训练最终模型... ---")
model.fit(X_scaled)

# 3. 获取模型“发现”的标签 (0, 1, 或 2)
clusters = model.labels_
# 获取3个“质心”的坐标
centroids = model.cluster_centers_

print(f"模型“发现”的标签 (前20个): {clusters[:20]}")

# -------------------------------------------------------------------
# 第7步：可视化评估 (Evaluate)
# -------------------------------------------------------------------
# 我们没有 y_test，所以我们“画出来”看
print("--- 正在绘制最终的聚类图表... ---")
plt.figure(figsize=(10, 6))

# 我们只用前两个特征 (X轴 和 Y轴) 来画图
# X_scaled[:, 0] -> 所有花的“花萼长度”
# X_scaled[:, 1] -> 所有花的“花萼宽度”

# **画出数据点**
# c=clusters 会让 matplotlib 根据模型分配的标签(0, 1, 2)自动上色
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', marker='o', s=50, label='Data Points')

# **画出质心**
#
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids (质心)')

plt.title(f'K-Means 聚类 (K={best_k})')
plt.xlabel(iris.feature_names[0]) # 'sepal length (cm)'
plt.ylabel(iris.feature_names[1]) # 'sepal width (cm)'
plt.legend()
plt.grid(True)
plt.show() # **这会弹出第二个图表**


# 第7步：(可选) “上帝视角”的验证
# (我们把“假装”不知道的“标准答案”拿出来做对比)
# -------------------------------------------------------------------
y_true = iris.target # 这就是真实的“品种”标签 (0, 1, 2)

print("\n--- 正在绘制“真实”的数据分布图... ---")
plt.figure(figsize=(10, 6))

# **画出“真实”的3个簇**
# 我们使用 y_true (标准答案) 来上色
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_true, cmap='viridis', marker='o', s=50)

plt.title('真实数据分布 (标准答案)')
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.grid(True)
plt.show() # **这会弹出第三个图表**


print("\n--- 正在绘制 3D 聚类图表... ---")
fig = plt.figure(figsize=(10, 8))
# 告诉 matplotlib 我们要一个 3D 投影
ax = fig.add_subplot(111, projection='3d')

# **画出数据点 (3D)**
# X 轴: 'sepal length' (X_scaled[:, 0])
# Y 轴: 'sepal width'  (X_scaled[:, 1])
# Z 轴: 'petal length' (X_scaled[:, 2])
# c=clusters 仍然用我们 K-Means 发现的标签来上色
ax.scatter(X_scaled[:, 0], X_scaled[:, 1], X_scaled[:, 2], 
           c=clusters, cmap='viridis', marker='o', s=50, label='Data Points')

# **画出质心 (3D)**
ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], 
           c='red', marker='X', s=250, label='Centroids (质心)')

ax.set_title(f'K-Means 聚类 (K={best_k}) - 3D 视图')
# 设置3个轴的标签
ax.set_xlabel(iris.feature_names[0]) # 'sepal length (cm)'
ax.set_ylabel(iris.feature_names[1]) # 'sepal width (cm)'
ax.set_zlabel(iris.feature_names[2]) # 'petal length (cm)'

ax.legend()
plt.show() # **这会弹出第四个图表**