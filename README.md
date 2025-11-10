# 机器学习学习项目 (Machine Learning Learning Project)

这是一个Machine Learning学习项目，包含了5种常用的机器学习算法的实现示例。🎯

## 📚 项目简介

本项目可以帮助初学者理解和实践机器学习的基本算法，每个示例都包含详细的中文注释，便于学习。💡

## 🎯 包含的算法

### 1. 📈 线性回归 (Linear Regression)
**文件**: `ml_linear_regression.py`
- **类型**: 监督学习 - 回归 📊
- **数据集**: 工资与工作经验数据 💰
- **功能**: 预测工资（基于工作经验）🔮
- **评估指标**: R² 分数 📏
- **可视化**: 散点图与回归线 📉

### 2. 🎯 逻辑回归 (Logistic Regression)
**文件**: `ml_logistic_regression.py`
- **类型**: 监督学习 - 分类 🏷️
- **数据集**: 乳腺癌数据集 (Breast Cancer) 🏥
- **功能**: 二分类任务（良性/恶性）🔀
- **评估指标**: 准确率、混淆矩阵、分类报告 📊
- **可视化**: 混淆矩阵热力图 🔥

### 3. 🌳 决策树 (Decision Tree)
**文件**: `ml_decision_tree.py`
- **类型**: 监督学习 - 分类 🏷️
- **数据集**: 乳腺癌数据集 (Breast Cancer) 🏥
- **功能**: 二分类任务，演示过拟合现象 ⚠️
- **评估指标**: 训练集和测试集准确率对比 📈📉

### 4. 🌲 随机森林 (Random Forest)
**文件**: `ml_random_forest.py`
- **类型**: 监督学习 - 分类（集成学习）🤝
- **数据集**: 乳腺癌数据集 (Breast Cancer) 🏥
- **功能**: 二分类任务，展示特征重要性分析 🔍
- **评估指标**: 训练集和测试集准确率 📊
- **特色**: 特征重要性排序 ⭐

### 5. 🎨 K-Means 聚类 (K-Means Clustering)
**文件**: `ml_kmeans_clustering.py`
- **类型**: 无监督学习 - 聚类 🔮
- **数据集**: 鸢尾花数据集 (Iris) 🌸
- **功能**: 数据聚类分析 🔍
- **评估方法**: 肘部法则确定最佳K值 📐
- **可视化**: 2D散点图、3D散点图、真实数据分布对比 📊🎨

## 🚀 快速开始

### 环境要求
- 🐍 Python 3.7+
- 📦 所需的Python包（见 requirements.txt）

### 安装步骤

1. **📥 克隆或下载项目**
```bash
cd ML
```

2. **📦 安装依赖**
```bash
pip install -r requirements.txt
```

3. **▶️ 运行示例**

运行任意一个算法示例：
```bash
# 线性回归
python ml_linear_regression.py

# 逻辑回归
python ml_logistic_regression.py

# 决策树
python ml_decision_tree.py

# 随机森林
python ml_random_forest.py

# K-Means 聚类
python ml_kmeans_clustering.py
```

## 📦 依赖包

主要依赖包：
- `scikit-learn` - 机器学习算法库 🤖
- `numpy` - 数值计算 🔢
- `pandas` - 数据处理 📊
- `matplotlib` - 数据可视化 📈
- `seaborn` - 高级数据可视化 🎨

详细依赖列表请查看 `requirements.txt`

## 📖 学习路径建议

1. **🚪 入门**: 从线性回归开始，理解监督学习的基本流程
2. **🏷️ 分类**: 学习逻辑回归，了解分类任务
3. **🌳 树模型**: 学习决策树，理解过拟合问题
4. **🤝 集成学习**: 学习随机森林，了解如何提升模型性能
5. **🔮 无监督学习**: 学习K-Means聚类，探索无标签数据

## 🎓 学习要点

每个文件都包含：
- ✅ 详细的中文注释
- ✅ 完整的数据处理流程
- ✅ 模型训练和评估
- ✅ 结果可视化（部分算法）

## 📝 项目结构

```
ML/
├── README.md                    # 项目说明文档
├── requirements.txt              # 依赖包列表
├── .gitignore                   # Git忽略文件
├── ml_linear_regression.py      # 线性回归示例
├── ml_logistic_regression.py    # 逻辑回归示例
├── ml_decision_tree.py          # 决策树示例
├── ml_random_forest.py          # 随机森林示例
└── ml_kmeans_clustering.py      # K-Means聚类示例
```

## 🔍 数据集说明

- **🏥 乳腺癌数据集**: 来自 scikit-learn，包含569个样本，30个特征
- **🌸 鸢尾花数据集**: 来自 scikit-learn，包含150个样本，4个特征
- **💰 工资数据**: 自定义数据集，包含10个样本

## 💡 提示

- 🔄 所有示例都使用 `random_state=42` 确保结果可复现
- 📚 建议按顺序学习，每个算法都建立在前一个的基础上
- 🧪 可以尝试修改参数，观察结果变化
- 👀 注意观察训练集和测试集性能的差异

## 📄 许可证

本项目仅用于学习目的。📖

## 🤝 贡献

欢迎提出改进建议和学习心得！💬✨

---

**Happy Learning! 🎉**

---

*Created with ❤️ by Lewis*
