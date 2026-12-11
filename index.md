# 机器学习

三天入门课程，从准备数据开始，逐步完成分类、回归和聚类练习。

## 课程目录

| 课次 | 学习内容 |
|---|---|
| [Day 01 · 机器学习与特征工程](day01.html) | 数据集划分、特征提取、缩放、特征选择、PCA |
| [Day 02 · 分类算法](day02.html) | K 近邻、交叉验证、朴素贝叶斯、决策树、随机森林 |
| [Day 03 · 回归与聚类](day03.html) | 线性回归、岭回归、逻辑回归、模型保存、K-means |

## 开始练习

从 [课程仓库](https://github.com/li331368859/machine-learning) 下载完整项目，在项目根目录运行课件示例。

本项目涉及的库包括：

```bash
python -m pip install numpy pandas scipy scikit-learn jieba joblib
```

配套数据可单独下载：

- Day 01：[约会数据](data/dating.txt)、[股票指标](data/factor_returns.csv)
- Day 02：[签到位置区域样本](data/FBlocation/train_local.csv)、[泰坦尼克号数据](data/titanic.csv)
- Day 03：[Instacart 用户品类教学样本](data/instacart_user_aisle_sample.csv)

完整 Instacart 案例需要原始数据。完整 20 类新闻案例首次运行需要联网下载数据。
