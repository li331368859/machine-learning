# 回归与聚类算法

学完本节，你能比较回归模型的误差，识别欠拟合和过拟合，读懂二分类的概率与评估指标，并用 K-means 给无标签数据分组。

# 线性回归

## 学习目标

- 目标
  - 记忆线性回归的原理过程
  - 应用LinearRegression或SGDRegressor实现回归预测
  - 记忆回归算法的评估标准及其公式
- 应用
  - 糖尿病数据回归

#### 回忆一下回归问题的判定是什么？

## 1、 线性回归的原理

## 1.1 线性回归应用场景

- 房价预测
- 销售额度预测
- 金融：贷款额度预测、利用线性回归以及系数分析因子

![销售额度](<配图/%E9%94%80%E5%94%AE%E9%A2%9D%E5%BA%A6.png>)

## 1.2 什么是线性回归

#### 1.2.1定义与公式

线性回归(Linear regression)是利用**回归方程(函数)**对一个或**多个自变量(特征值)和因变量(目标值)之间**关系进行建模的一种分析方式。

- 特点：只有一个自变量的情况称为单变量回归，大于一个自变量情况的叫做多元回归

![线性回归公式](<配图/%E7%BA%BF%E6%80%A7%E5%9B%9E%E5%BD%92%E5%85%AC%E5%BC%8F.png>)

那么怎么理解呢？我们来看几个例子

- **期末成绩：0.7×考试成绩+0.3×平时成绩**
- **房子价格 = 0.02×中心区域的距离 + 0.04×城市一氧化氮浓度 + (-0.12×自住房平均房价) + 0.254×城镇犯罪率**

上面两个例子，**我们看到特征值与目标值之间建立的一个关系，这个可以理解为回归方程**。

#### 1.2.2 线性回归的特征与目标的关系分析

对输入特征而言，一个特征的线性回归可画成直线，两个特征可画成平面。

![线性关系图](<配图/%E7%BA%BF%E6%80%A7%E5%85%B3%E7%B3%BB%E5%9B%BE.png>)

![多变量线性关系](<配图/%E5%A4%9A%E5%8F%98%E9%87%8F%E7%BA%BF%E6%80%A7%E5%85%B3%E7%B3%BB.png>)

![非线性关系](<配图/%E9%9D%9E%E7%BA%BF%E6%80%A7%E5%85%B3%E7%B3%BB.png>)

若原始变量与目标之间呈曲线，可把平方项当成新特征，例如用 `x` 和 `x²` 共同预测。模型仍对待估系数保持线性。

## 2、线性回归的损失和优化原理（理解记忆）

**假设刚才的房子例子，真实的数据之间存在这样的关系**

```text
真实关系：真实房子价格 = 0.02×中心区域的距离 + 0.04×城市一氧化氮浓度 + (-0.12×自住房平均房价) + 0.254×城镇犯罪率
```

那么现在呢，我们随意指定一个关系（猜测）

```text
随机指定关系：预测房子价格 = 0.25×中心区域的距离 + 0.14×城市一氧化氮浓度 + 0.42×自住房平均房价 + 0.34×城镇犯罪率
```

请问这样的话，会发生什么？真实结果与我们预测的结果之间是不是存在一定的误差呢？类似这样样子

![误差](<配图/%E8%AF%AF%E5%B7%AE.png>)

那么存在这个误差，我们将这个误差给衡量出来

### 2.1 损失函数

总损失定义为：

![线性回归损失函数](<配图/%E7%BA%BF%E6%80%A7%E5%9B%9E%E5%BD%92%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.png>)

- y\_i为第i个训练样本的真实值
- h(x\_i) 为第 i 个样本的预测值
- 最小二乘法选择使训练样本的残差平方和最小的系数

**如何去减少这个损失，使我们预测的更加准确些？既然存在了这个损失，我们一直说机器学习有自动学习的功能，在线性回归这里更是能够体现。这里可以通过一些优化方法去优化（其实是数学当中的求导功能）回归的总损失！！！**

## 2.2 优化算法

**如何去求模型当中的W，使得损失最小？（目的是找到最小损失对应的W值）**

线性回归经常使用的两种优化算法

- 正规方程

![正规方程](<配图/%E6%AD%A3%E8%A7%84%E6%96%B9%E7%A8%8B.png>)

> 理解：X为特征值矩阵，y为目标值矩阵。直接求到最好的结果
>
>  显式求逆需要满足相应条件，特征高度相关时也可能数值不稳定。实际求解可使用更稳健的数值分解。

![损失行数求解1](<配图/%E6%8D%9F%E5%A4%B1%E8%A1%8C%E6%95%B0%E6%B1%82%E8%A7%A31.png>)

- **梯度下降(Gradient Descent)**

![梯度下降公式](<配图/%E6%A2%AF%E5%BA%A6%E4%B8%8B%E9%99%8D%E5%85%AC%E5%BC%8F.png>)

> 理解：α为学习速率，需要手动指定（超参数），α旁边的整体表示方向
>
>  沿着负梯度方向更新系数。步长过大可能越过最优点，步长过小则可能收敛缓慢。
>
>  使用：面对训练数据规模十分庞大的任务 ，能够找到较好的结果

我们通过两个图更好理解梯度下降的过程

![单变量的梯度下降](<配图/%E5%8D%95%E5%8F%98%E9%87%8F%E7%9A%84%E6%A2%AF%E5%BA%A6%E4%B8%8B%E9%99%8D.png>)

![多变量的梯度下降](<配图/%E5%A4%9A%E5%8F%98%E9%87%8F%E7%9A%84%E6%A2%AF%E5%BA%A6%E4%B8%8B%E9%99%8D.png>)

**所以有了梯度下降这样一个优化算法，回归就有了"自动学习"的能力**

### 2.3 优化动态图演示

![线性回归优化动态图](<配图/%E7%BA%BF%E6%80%A7%E5%9B%9E%E5%BD%92%E4%BC%98%E5%8C%96%E5%8A%A8%E6%80%81%E5%9B%BE.gif>)

## 3、 线性回归API

- `LinearRegression()` 直接求解最小二乘问题。图中的正规方程用于理解求解思路，库会使用数值求解方法。
- `SGDRegressor(loss="squared_error")` 通过样本梯度逐步更新系数，学习率和特征尺度会影响收敛。
- 两者都可通过 `coef_` 查看系数，通过 `intercept_` 查看截距。

## 4、案例：预测糖尿病数据集的连续目标

使用 scikit-learn 自带的 `load_diabetes()`，无需下载。目标是数据集提供的疾病进展定量指标，本例用于学习回归评估。下面两张原图展示旧房价案例，仅用于识别“输入特征”和“连续目标”的对应关系。

![房价数据集介绍](<配图/%E6%88%BF%E4%BB%B7%E6%95%B0%E6%8D%AE%E9%9B%86%E4%BB%8B%E7%BB%8D.png>)

![属性](<配图/%E5%B1%9E%E6%80%A7.png>)

### 4.1 划分数据与评估

两种方法使用相同划分。均方误差（MSE）是预测误差的平方均值，平方会放大较大的误差。RMSE 是 MSE 的平方根，与目标值同单位。

![线性回归评估](<配图/%E7%BA%BF%E6%80%A7%E5%9B%9E%E5%BD%92%E8%AF%84%E4%BC%B0.png>)

### 4.2 代码

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, scaled=False)
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X, y, test_size=0.25, random_state=22
)
linear = make_pipeline(StandardScaler(), LinearRegression())
sgd = make_pipeline(
    StandardScaler(),
    SGDRegressor(loss="squared_error", penalty=None, random_state=22),
)
for name, model in [("最小二乘", linear), ("随机梯度下降", sgd)]:
    model.fit(X_reg_train, y_reg_train)
    prediction = model.predict(X_reg_test)
    mse = mean_squared_error(y_reg_test, prediction)
    print(f"{name}：MSE={mse:.2f}，RMSE={mse ** 0.5:.2f}")
```

### 4.3 正规方程和梯度下降对比

![正规方程和梯度下降对比](<配图/%E6%AD%A3%E8%A7%84%E6%96%B9%E7%A8%8B%E5%92%8C%E6%A2%AF%E5%BA%A6%E4%B8%8B%E9%99%8D%E5%AF%B9%E6%AF%94.png>)

| 比较项 | 梯度下降 | 正规方程思路 |
|---|---|---|
| 学习率 | 需要设置或由策略调节 | 无需学习率 |
| 求解方式 | 迭代更新参数 | 求解线性方程或使用数值分解 |
| 使用考虑 | 可逐步处理数据，需注意尺度和收敛 | 适合直接求解，成本取决于样本数、特征数和矩阵结构 |

## 5、拓展-关于优化方法GD、SGD、SAG

### 5.1 GD

**梯度下降(Gradient Descent)，原始的梯度下降法需要计算所有样本的值才能够得出梯度，计算量大，所以后面才有会一系列的改进。**

### 5.2 SGD

**随机梯度下降(Stochastic gradient descent)是一个优化方法。它在一次迭代时只考虑一个训练样本。**

- SGD的优点是：
  - 高效
  - 容易实现
- SGD的缺点是：
  - SGD需要许多超参数：比如正则项参数、迭代数。
  - SGD对于特征标准化是敏感的。

### 5.3 SAG

随机平均梯度法(Stochasitc Average Gradient)，由于收敛的速度太慢，有人提出SAG等基于梯度下降的算法

> Scikit-learn：岭回归和逻辑回归可选择 SAG 求解器，SGDRegressor 使用随机梯度下降

## 6、总结

- 线性回归的损失函数-均方误差
- 线性回归的优化方法
  - 正规方程
  - 梯度下降
- 线性回归的性能衡量方法-均方误差
- sklearn的SGDRegressor API 参数

# 欠拟合与过拟合

## 学习目标

- 目标
  - 说明线性回归（不带正则化）的缺点
  - 说明过拟合与欠拟合的原因以及解决方法
- 应用
  - 无

### 问题：训练数据训练的很好啊，误差也不大，为什么在测试集上面有问题呢？

当算法在某个数据集当中出现这种情况，可能就出现了过拟合现象。

## 1、 什么是过拟合与欠拟合

- 欠拟合

![欠拟合](<配图/%E6%AC%A0%E6%8B%9F%E5%90%88.png>)

- 过拟合

![过拟合](<配图/%E8%BF%87%E6%8B%9F%E5%90%88.png>)

- 分析
  - 第一种情况：因为机器学习到的天鹅特征太少了，导致区分标准太粗糙，不能准确识别出天鹅。
  - 第二种情况：机器已经基本能区别天鹅和其他动物了。然后，很不巧已有的天鹅图片全是白天鹅的，于是机器经过学习后，会认为天鹅的羽毛都是白的，以后看到羽毛是黑的天鹅就会认为那不是天鹅。

### 1.1 定义

| 观察到的误差 | 可能情况 |
|---|---|
| 训练误差高，验证误差也高 | 欠拟合，模型可能没有捕捉到主要规律 |
| 训练误差低，验证误差明显更高 | 过拟合，模型可能学到了训练数据的细节或噪声 |

![欠拟合过拟合图示](<配图/%E6%AC%A0%E6%8B%9F%E5%90%88%E8%BF%87%E6%8B%9F%E5%90%88%E5%9B%BE%E7%A4%BA.png>)

用验证集诊断和调整模型，测试集留到最后评估。若训练和验证数据来自不同分布，也要检查误差差距是否来自数据本身。

## 2、 原因以及解决办法

- 欠拟合：从补充有用特征、改善特征表示、适当提高模型复杂度或减弱正则化入手。
- 过拟合：可减小模型复杂度、加强正则化，或增加有代表性的训练样本。

![模型复杂](<配图/%E6%A8%A1%E5%9E%8B%E5%A4%8D%E6%9D%82.png>)

![正则化](<配图/%E6%AD%A3%E5%88%99%E5%8C%96.png>)

正则化给过大的参数加上代价。下一节用岭回归观察惩罚力度怎样影响模型。

### 2.1 正则化类别

- L2正则化
  - 作用：可以使得其中一些W的都很小，都接近于0，削弱某个特征的影响
  - 优点：在相同特征尺度下，L2 惩罚能抑制过大的系数。力度仍需看验证结果
  - Ridge回归
- L1正则化
  - 作用：可以使得其中一些W的值直接为0，删除这个特征的影响
  - LASSO回归

### 2.2 拓展-原理(了解)

> 在线性模型误差独立、同方差且服从正态分布的设定下，最小二乘对应极大似然估计。再给系数加入高斯先验或拉普拉斯先验，分别可得到与 L2 或 L1 惩罚对应的最大后验估计。

# 线性回归的改进-岭回归

## 学习目标

- 目标
  - 说明岭回归的原理即与线性回归的不同之处
  - 说明正则化对于权重参数的影响
  - 说明L1和L2正则化的区别
- 应用
  - 糖尿病数据回归

## 1、 带有L2正则化的线性回归-岭回归

岭回归，其实也是一种线性回归。只不过在算法建立回归方程时候，加上正则化的限制，从而达到解决过拟合的效果

### 1.1 API

岭回归在最小二乘目标中加上 `alpha × 系数平方和`。`Ridge(alpha=1.0)` 中的 `alpha` 越大，惩罚越强。系数可用 `coef_` 查看，截距可用 `intercept_` 查看。

先用 `StandardScaler` 统一特征尺度，再由流水线拟合岭回归。待比较的 `alpha` 应由训练集内部的验证决定。

### 1.2 观察正则化程度的变化，对结果的影响？

![正则化力度](<配图/%E6%AD%A3%E5%88%99%E5%8C%96%E5%8A%9B%E5%BA%A6.png>)

在同一尺度下，增大 `alpha` 通常会缩小系数向量的整体大小。过强的惩罚也可能欠拟合。

### 1.3 用交叉验证选择惩罚力度

沿用线性回归的训练集和测试集。每一折的标准化只用当轮的训练数据拟合。

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

ridge = make_pipeline(StandardScaler(), Ridge())
search = GridSearchCV(
    ridge, {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]},
    cv=5, scoring="neg_mean_squared_error",
)
search.fit(X_reg_train, y_reg_train)
print("最佳 alpha：", search.best_params_["ridge__alpha"])
print("平均验证 MSE：", -search.best_score_)
print("岭回归测试 MSE：", mean_squared_error(y_reg_test, search.predict(X_reg_test)))
```

# 分类算法-逻辑回归与二分类

## 学习目标

- 目标
  - 说明逻辑回归的损失函数
  - 说明逻辑回归的优化方法
  - 说明sigmoid函数
  - 知道逻辑回归的应用场景
  - 知道精确率、召回率指标的区别
  - 知道F1-score指标说明召回率的实际意义
  - 说明如何解决样本不均衡情况下的评估
  - 了解ROC曲线的意义说明AUC指标大小
  - 应用classification\_report实现精确率、召回率计算
  - 应用roc\_auc\_score实现指标计算
- 应用
  - 癌症患者预测

逻辑回归（Logistic Regression）是机器学习中的一种分类模型，逻辑回归是一种分类算法，虽然名字中带有回归，但是它与回归之间有一定的联系。由于算法的简单和高效，在实际中应用非常广泛。

## 1、逻辑回归的应用场景

- 广告点击率
- 是否为垃圾邮件
- 是否患病
- 金融诈骗
- 虚假账号

看到上面的例子，我们可以发现其中的特点，那就是都属于两个类别之间的判断。逻辑回归就是解决二分类问题的利器

## 2、 逻辑回归的原理

### 2.1 输入

![逻辑回归输入](<配图/%E9%80%BB%E8%BE%91%E5%9B%9E%E5%BD%92%E8%BE%93%E5%85%A5.png>)

逻辑回归的输入就是一个线性回归的结果。

### 2.2 激活函数

- sigmoid函数

![sigmoid公式](<配图/sigmoid%E5%85%AC%E5%BC%8F.png>)

- 分析
  - 回归的结果输入到sigmoid函数当中
  - 输出结果：\[0, 1\]区间中的一个概率值，默认为0.5为阈值

> 本例把关注的类别记为 1（正类），另一类记为 0（负类）。标签编码由任务指定。

若将感兴趣的类别记为 1，模型输出的 0.6 表示它对该类别的估计概率。在 0.5 阈值下，0.6 判为 1，0.3 判为 0。阈值影响决策，训练时用概率计算对数损失。

#### 所以接下来我们回忆之前的线性回归预测结果我们用均方误差衡量，那如果对于逻辑回归，我们预测的结果不对该怎么去衡量这个损失呢？我们来看这样一张图

![逻辑回归运算过程](<配图/%E9%80%BB%E8%BE%91%E5%9B%9E%E5%BD%92%E8%BF%90%E7%AE%97%E8%BF%87%E7%A8%8B.png>)

那么如何去衡量逻辑回归的预测结果与真实结果的差异呢？

### 2.3 损失以及优化

#### 2.3.1 损失

逻辑回归的损失，称之为**对数似然损失**，公式如下：

- 分开类别：

![单个对数似然损失](<配图/%E5%8D%95%E4%B8%AA%E5%AF%B9%E6%95%B0%E4%BC%BC%E7%84%B6%E6%8D%9F%E5%A4%B1.png>)

怎么理解单个的式子呢？这个要根据log的函数图像来理解

![单个损失解释](<配图/%E5%8D%95%E4%B8%AA%E6%8D%9F%E5%A4%B1%E8%A7%A3%E9%87%8A.png>)

- 综合完整损失函数

![完整对数似然损失](<配图/%E5%AE%8C%E6%95%B4%E5%AF%B9%E6%95%B0%E4%BC%BC%E7%84%B6%E6%8D%9F%E5%A4%B1.png>)

> 看到这个式子，其实跟我们讲的信息熵类似。

接下来我们呢就带入上面那个例子来计算一遍，就能理解意义了。

![损失计算过程](<配图/%E6%8D%9F%E5%A4%B1%E8%AE%A1%E7%AE%97%E8%BF%87%E7%A8%8B.png>)

> 我们已经知道，给真实类别的概率越高，负对数损失越小。对一个错误结论越有把握，惩罚就越大。

#### 2.3.2 优化

求解器更新系数以降低整体对数损失，使模型倾向于给真实类别分配更高的概率。

## 3、逻辑回归API

- `LogisticRegression(max_iter=2000)` 拟合逻辑回归。`C` 是正则化强度的倒数，越小表示惩罚越强。
- `predict_proba` 按 `classes_` 的顺序输出类别概率。`predict` 输出类别标签。
- 正类由任务明确指定。本教材将恶性记为 1、良性记为 0，以便解释召回率和 ROC。

## 4、 案例：癌症分类预测-良／恶性乳腺癌肿瘤预测

- 数据介绍

![癌症数据](<配图/%E7%99%8C%E7%97%87%E6%95%B0%E6%8D%AE.png>)

上面的配图来自原课件的旧版数据。代码改用 scikit-learn 自带的 Wisconsin Diagnostic Breast Cancer 教学数据，共 569 条样本、30 个特征，无需联网。内置标签中的恶性原为 0，本例把它映射为 1。

### 4.1 分析

按标签分层划分。将标准化与逻辑回归放在同一流水线中，模型拟合后同时取得预测标签和恶性的预测概率。

### 4.2 代码

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

X, original_labels = load_breast_cancer(return_X_y=True)
y = (original_labels == 0).astype(int)
X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=22
)
classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
classifier.fit(X_cls_train, y_cls_train)
labels = classifier.predict(X_cls_test)
positive_col = list(classifier.classes_).index(1)
scores = classifier.predict_proba(X_cls_test)[:, positive_col]
print("测试准确率：", classifier.score(X_cls_test, y_cls_test))
```

## 5、分类的评估方法

准确率给出整体概况。若更关心漏报，就需要单独看正类召回率。原图用日常评价场景提示我们，评估时要先确定关心什么。

![手机评判好坏](<配图/%E6%89%8B%E6%9C%BA%E8%AF%84%E5%88%A4%E5%A5%BD%E5%9D%8F.png>)

### 5.1 精确率与召回率

#### 5.1.1混淆矩阵

在二分类中，真实标签与预测标签组成四种情况：真正例、假正例、真负例、假负例。混淆矩阵也可扩展到多分类。

![混淆矩阵](<配图/%E6%B7%B7%E6%B7%86%E7%9F%A9%E9%98%B5.png>)

#### 5.1.2 精确率(Precision)与召回率(Recall)

- 精确率：预测结果为正例样本中真实为正例的比例（了解）

![精确率](<配图/%E7%B2%BE%E7%A1%AE%E7%8E%87.png>)

- 召回率：真实为正例的样本中预测结果为正例的比例（查的全，对正样本的区分能力）

![召回率](<配图/%E5%8F%AC%E5%9B%9E%E7%8E%87.png>)

那么怎么更好理解这个两个概念

![精确率与召回率理解](<配图/%E7%B2%BE%E7%A1%AE%E7%8E%87%E4%B8%8E%E5%8F%AC%E5%9B%9E%E7%8E%87%E7%90%86%E8%A7%A3.png>)

还有其他的评估标准，F1 是精确率和召回率的调和平均

![F1](<配图/F1.png>)

#### 5.1.3 分类评估报告API

以恶性为正类时，漏掉的恶性样本是 FN。`confusion_matrix` 按真实类别排列各行，按预测类别排列各列。

```python
from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(y_cls_test, labels, labels=[0, 1]))
print(classification_report(
    y_cls_test, labels, labels=[0, 1], target_names=["良性", "恶性"]
))
```

如果 100 个样本里有 99 个属于同一类，全部预测成该类也能有 99% 的准确率。此时需要看各类别的召回率和误报情况。

#### 问题：如何衡量样本不均衡下的评估？

### 5.2 ROC曲线与AUC指标

#### 5.2.1 知道TPR与FPR

- TPR = TP / (TP + FN)
  - 所有真实类别为1的样本中，预测类别为1的比例
- FPR = FP / (FP + TN)
  - 所有真实类别为0的样本中，预测类别为1的比例

### 5.2.2 ROC曲线

ROC 曲线的横轴是假正例率 FPR，纵轴是真正例率 TPR。逐步改变阈值，就可以看到召回率和误报率如何一起变化。对角线对应无区分能力的参考表现，AUC 为 0.5。

![ROC](<配图/ROC.png>)

#### 5.2.3AUC指标

ROC-AUC 的取值范围是 0 到 1。它衡量排序能力：随机取一对正负样本，正样本得分较高记为 1，相同记为 0.5，较低记为 0。AUC 为 1 表示这批数据上的正、负样本得分能完全分开，实际预测仍要选合适的阈值。

```python
from sklearn.metrics import roc_auc_score

print("ROC-AUC：", roc_auc_score(y_cls_test, scores))
```

ROC-AUC 用连续概率或决策分数计算。若关心某个阈值下的漏报或误报，还应查看该阈值下的混淆矩阵、精确率和召回率。类别很不均衡时，也可另外查看精确率–召回率曲线。

# 模型保存和加载

## 学习目标

- 目标
  - 应用joblib实现模型的保存与加载
- 应用
  - 无

当训练或者计算好一个模型之后，那么如果别人需要我们提供结果预测，就需要保存模型（主要是保存算法的参数）

## 1、sklearn模型的保存和加载API

直接导入 `joblib`，把预处理和模型一起保存。这里只加载自己刚生成的文件。

## 2、线性回归模型的保存与加载

```python
import joblib
import numpy as np

model_path = "day03_linear.joblib"
joblib.dump(linear, model_path)
restored = joblib.load(model_path)

before = linear.predict(X_reg_test[:3])
after = restored.predict(X_reg_test[:3])
np.testing.assert_allclose(before, after)
print("重载后的预测：", after)
```

加载后的流水线可以直接接收原始特征，无需重新拟合标准化器。复现时记录 Python 和 scikit-learn 的版本。

# 无监督学习-K-means算法

## 学习目标

- 目标
  - 说明K-means算法原理
  - 说明K-means的性能评估标准轮廓系数
  - 说明K-means的优缺点
- 应用
  - instacart用户聚类

#### 回忆非监督学习的特点？

## 1、 什么是无监督学习

![人员聚类](<配图/%E4%BA%BA%E5%91%98%E8%81%9A%E7%B1%BB.png>)

- 一家广告平台需要根据相似的人口学特征和购买习惯将美国人口分成不同的小组，以便广告客户可以通过有关联的广告接触到他们的目标客户。
- Airbnb 需要将自己的房屋清单分组成不同的社区，以便用户能更轻松地查阅这些清单。
- 一个数据科学团队需要降低一个大型数据集的维度的数量，以便简化建模和降低文件大小。

我们可以怎样最有用地对其进行归纳和分组？我们可以怎样以一种压缩格式有效地表征数据？**这都是无监督学习的目标，之所以称之为无监督，是因为这是从无标签的数据开始学习的。**

## 2、 无监督学习包含算法

- 聚类
  - K-means(K均值聚类)
- 降维
  - PCA

## 3、 K-means原理

我们先来看一下一个K-means的聚类效果图

![K-means如何聚类效果](<配图/K-means%E5%A6%82%E4%BD%95%E8%81%9A%E7%B1%BB%E6%95%88%E6%9E%9C.png>)

### 3.1 K-means聚类步骤

- 1、随机设置K个特征空间内的点作为初始的聚类中心
- 2、对每个样本计算它到 K 个中心的距离，分到最近的中心所在的簇
- 3、接着对着标记的聚类中心之后，重新计算出每个聚类的新中心点（平均值）
- 4、重复分配和更新中心，直至变化足够小或达到迭代上限

我们以一张图来解释效果

![K-means过程分析](<配图/K-means%E8%BF%87%E7%A8%8B%E5%88%86%E6%9E%90.png>)

## 4、K-meansAPI

- `KMeans(n_clusters=4, n_init=10, random_state=22)`：指定簇数，尝试多组初始中心，并固定随机种子。
- `fit_predict(X)` 返回每个样本的簇编号。簇编号用于区分分组，没有预先定义的类别含义。
- `cluster_centers_` 保存聚类中心，可用来解释各组的特征。

## 5、 案例：k-means对Instacart Market用户聚类

### 5.1 分析

与 Day 01 的用户 × 品类交叉表衔接。本课配套文件 `data/instacart_user_aisle_sample.csv` 使用原始前 100,000 条订单商品明细汇总，固定随机种子抽取 500 位用户。每行是一位用户，每列是一个品类的购买次数。

今天要比较购买构成，所以把每行次数转换为比例，再保留 10 个主成分。用户 ID 只用作索引。聚类结果用于描述该教学样本。

### 5.2 代码

```python
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

purchases = pd.read_csv("data/instacart_user_aisle_sample.csv", index_col="user_id")
shares = purchases.div(purchases.sum(axis=1), axis=0)
cust = PCA(n_components=10, svd_solver="full").fit_transform(shares)
km = KMeans(n_clusters=4, n_init=10, random_state=22)
clusters = km.fit_predict(cust)
print(pd.Series(clusters).value_counts().sort_index())
```

#### 问题：如何去评估聚类的效果呢？

## 6、Kmeans性能评估指标

### 6.1 轮廓系数

![轮廓系数公式](<配图/%E8%BD%AE%E5%BB%93%E7%B3%BB%E6%95%B0%E5%85%AC%E5%BC%8F.png>)

> 对样本 i，aᵢ 是它到同簇其他样本的平均距离。分别求它到各其他簇样本的平均距离，其中最小值为 bᵢ。整体轮廓系数是各样本轮廓系数的平均值。

### 6.2 轮廓系数值分析

![](<配图/%E8%BD%AE%E5%BB%93%E7%B3%BB%E6%95%B0%E5%88%86%E6%9E%90.png>)

- 分析过程（我们以一个蓝1点为例）

   
  - 1、计算出蓝1离本身族群所有点的距离的平均值a\_i
  - 2、蓝1到其它两个族群的距离计算出平均值红平均，绿平均，取最小的那个距离作为b\_i
  - 根据公式：极端值考虑：如果b\_i \>\>a\_i: 那么公式结果趋近于1；如果a\_i\>\>\>b\_i: 那么公式结果趋近于-1

### 6.3 结论

**如果b\_i\>\>a\_i:趋近于1效果越好， b\_i\<\<a\_i:趋近于-1，效果不好。轮廓系数的值是介于 \[-1,1\] ，越趋近于1代表内聚度和分离度都相对较优。**

### 6.4 轮廓系数API

- sklearn.metrics.silhouette\_score(X, labels)
  - 计算所有样本的平均轮廓系数
  - X：特征值
  - labels：被聚类标记的目标值

### 6.5 用户聚类结果评估

先比较几个 K 的分数，再看各组人数和主要品类。轮廓系数反映当前特征表示下簇的紧密和分离程度，组别是否有业务意义还需要解释。

```python
from sklearn.metrics import silhouette_score

for k in (2, 3, 4, 5):
    groups = KMeans(n_clusters=k, n_init=10, random_state=22).fit_predict(cust)
    print(f"K={k}：平均轮廓系数={silhouette_score(cust, groups):.3f}")

profiles = shares.groupby(clusters).mean()
for cluster, profile in profiles.iterrows():
    print(f"示例 K=4，簇 {cluster} 的前三个品类：", profile.nlargest(3).index.tolist())
```

## 7、K-means总结

- 特点分析：采用迭代式算法，直观易懂并且非常实用
- 缺点：容易收敛到局部最优解(多次聚类)

聚类可以独立作为探索方法。能否用于后续分类取决于任务和验证结果。

# 总结

- 回归预测连续值，可用 MSE 或 RMSE 比较同一任务的误差。
- 欠拟合和过拟合要结合训练与验证误差判断，岭回归用 L2 惩罚调节系数。
- 分类时用概率分数衡量排序，再根据实际代价选择阈值并查看混淆矩阵。
- 聚类没有预给定的标签，用轮廓系数与簇的业务含义一起判断结果。

# 每日作业

1. 对比最小二乘直接求解和随机梯度下降。岭回归增加了哪一项？
2. 如果训练误差低、验证误差高，先检查什么，可以怎样改进？
3. 计算 `TP=8、FN=2、FP=3、TN=7` 时的召回率与假正例率，并指出计算 ROC-AUC 应输入什么。
4. 用配套的用户品类表比较 K 为 2、3、4、5 的平均轮廓系数，再描述其中一组的主要品类。

### 参考答案

1. 直接法求解最小二乘问题，SGD 通过迭代更新系数。岭回归在误差项之外加入系数平方和的惩罚。
2. 检查训练与验证数据是否可比。如果模型过拟合，可减小复杂度或加强正则化。
3. 召回率为 8/10 = 0.8，假正例率为 3/10 = 0.3。ROC-AUC 使用预测概率或连续决策分数。
4. 记录各 K 的轮廓系数，并从簇内平均购买比例最高的品类描述用户群。
