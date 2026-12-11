# 分类算法

学完本节，你能训练、验证和评估分类模型，并能说出 K 近邻、朴素贝叶斯、决策树和随机森林各自依据什么作出预测。

# 数据集介绍与划分

## 学习目标

- 目标
  - 知道数据集的分为训练集和测试集
  - 知道sklearn的分类、回归数据集
- 应用
  - 无

拿到的数据是否全部都用来训练一个模型？

## 1、 数据集的划分

训练集用来拟合模型，验证集用来选择超参数，测试集在模型选定后用于评估。可沿用 Day 01 的鸢尾花例子，把样本按约 75% 和 25% 划分，验证在训练集内部完成。

`train_test_split(X, y, test_size=0.25, stratify=y, random_state=22)` 依次返回 `X_train, X_test, y_train, y_test`。`stratify=y` 让两部分尽量维持原有类别比例。

## 2、sklearn数据集介绍

### 2.1 API

- sklearn.datasets
  - 加载获取流行数据集
  - datasets.load\_\*()
    - 获取小规模数据集，数据包含在datasets里
  - datasets.fetch\_\*(data\_home=None)
    - 获取大规模数据集，需要从网络上下载，函数的第一个参数是data\_home，表示数据集下载的目录,默认是 \~/scikit\_learn\_data/

### 2.2分类和回归数据集

- 分类数据集

![分类数据集](<配图/%E5%88%86%E7%B1%BB%E6%95%B0%E6%8D%AE%E9%9B%86.png>)

- sklearn.datasets.fetch\_20newsgroups(data\_home=None,subset=‘train’)
  - subset: 'train'或者'test','all'，可选，选择要加载的数据集.训练集的“训练”，测试集的“测试”，两者的“全部”
- 回归数据集

![回归数据集](<配图/%E5%9B%9E%E5%BD%92%E6%95%B0%E6%8D%AE%E9%9B%86.png>)

### 2.3 返回类型

默认返回值通常是类似字典的 `Bunch`。鸢尾花的 `data` 是数值矩阵，新闻数据集的 `data` 是原始文本列表。两者的 `target` 都保存对应样本的标签。

# sklearn转换器和估计器

## 学习目标

- 目标
  - 知道sklearn的转换器和估计器流程
- 应用
  - 无

## 1、转换器和估计器

### 1.1 转换器

想一下之前做的特征工程的步骤？

`fit` 学习转换规则，`transform` 应用规则，`fit_transform` 在同一份数据上依次执行这两步。标准化示例先拟合训练集，再转换测试集。

```python
from sklearn.preprocessing import StandardScaler

X_train = [[1, 2, 3], [4, 5, 6]]
X_test = [[7, 8, 9], [10, 11, 12]]
scaler = StandardScaler()
print(scaler.fit_transform(X_train))  # 每列为 -1、1
print(scaler.transform(X_test))      # 每列为  3、5
```

### 1.2 估计器(sklearn机器学习算法的实现)

在sklearn中，估计器(estimator)是一个重要的角色，是一类实现了算法的API

- 1、用于分类的估计器：
  - sklearn.neighbors k-近邻算法
  - sklearn.naive\_bayes 贝叶斯
  - sklearn.linear\_model.LogisticRegression 逻辑回归
  - sklearn.tree.DecisionTreeClassifier 决策树
  - sklearn.ensemble.RandomForestClassifier 随机森林
- 2、用于回归的估计器：
  - sklearn.linear\_model.LinearRegression 线性回归
  - sklearn.linear\_model.Ridge 岭回归
- 3、用于无监督学习的估计器
  - sklearn.cluster.KMeans 聚类

### 1.3 估计器工作流程

![估计器工作流程](<配图/%E4%BC%B0%E8%AE%A1%E5%99%A8%E5%B7%A5%E4%BD%9C%E6%B5%81%E7%A8%8B.png>)

# K-近邻算法

## 学习目标

- 目标
  - 说明K-近邻算法的距离公式
  - 说明K-近邻算法的超参数K值以及取值问题
  - 说明K-近邻算法的优缺点
  - 应用KNeighborsClassifier实现分类
  - 了解分类算法的评估标准准确率
- 应用
  - Facebook签到位置预测

#### 问题：回忆分类问题的判定方法

## 什么是K-近邻算法

![地图K紧邻算法](<配图/%E5%9C%B0%E5%9B%BEK%E7%B4%A7%E9%82%BB%E7%AE%97%E6%B3%95.png>)

- 你的“邻居”来推断出你的类别

## 1、K-近邻算法(KNN)

### 1.1 定义

如果一个样本在特征空间中的**k个最相似(即特征空间中最邻近)的样本中的大多数属于某一个类别**，则该样本也属于这个类别。

> 来源：KNN算法最早是由Cover和Hart提出的一种分类算法

### 1.2 距离公式

两个样本的距离可以通过如下公式计算，又叫欧式距离

![距离公式](<配图/%E8%B7%9D%E7%A6%BB%E5%85%AC%E5%BC%8F.png>)

## 2、电影类型分析

假设我们有现在几部电影

![电影类型分析](<配图/%E7%94%B5%E5%BD%B1%E7%B1%BB%E5%9E%8B%E5%88%86%E6%9E%90.png>)

其中？ 号电影不知道类别，如何去预测？我们可以利用K近邻算法的思想

![电影距离计算](<配图/%E7%94%B5%E5%BD%B1%E8%B7%9D%E7%A6%BB%E8%AE%A1%E7%AE%97.png>)

### 2.1 问题

- 如果取的最近的电影数量不一样？会是什么结果？

### 2.2 K-近邻算法数据的特征工程处理

- 结合前面的约会对象数据，分析K-近邻算法需要做什么样的处理

## 3、K-近邻算法API

- sklearn.neighbors.KNeighborsClassifier(n\_neighbors=5,algorithm='auto') 
  - n\_neighbors：int,可选（默认= 5），k\_neighbors查询默认使用的邻居数
  - algorithm：{‘auto’，‘ball\_tree’，‘kd\_tree’，‘brute’}，可选用于计算最近邻居的算法：‘ball\_tree’将会使用 BallTree，‘kd\_tree’将使用 KDTree。‘auto’将尝试根据传递给fit方法的值来决定最合适的算法。 (不同实现方式影响效率)

先用鸢尾花走一遍完整流程。流水线在训练时计算缩放参数，预测时会复用这些参数。

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=22
)
iris_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
iris_model.fit(X_train, y_train)
print(iris_model.predict(X_test[:5]))
print("测试准确率：", iris_model.score(X_test, y_test))
```

## 4、案例：预测签到位置

![FBlocation介绍](<配图/FBlocation%E4%BB%8B%E7%BB%8D.png>)

数据介绍：将根据用户的位置，准确性和时间戳预测用户正在查看的业务。

```text
train.csv，test.csv 
row_id：登记事件的ID
xy：坐标
准确性：定位准确性 
时间：时间戳
place_id：业务的ID，这是您预测的目标
```

> 官网：[https://www.kaggle.com/navoshta/grid-knn/data](<https://www.kaggle.com/navoshta/grid-knn/data>)

### 4.1 分析

课件附带的 `data/FBlocation/train_local.csv` 从原训练集按坐标截取了一块小区域。用坐标和定位精度预测地点，只考察该区域内至少出现 4 次的地点。下面先固定训练集和测试集，下一节再用训练集选 K。

### 4.2 代码

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("data/FBlocation/train_local.csv")
counts = data["place_id"].value_counts()
data = data[data["place_id"].isin(counts[counts >= 4].index)]
X = data[["x", "y", "accuracy"]]
y = data["place_id"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=22
)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn.fit(X_train, y_train)
```

### 4.3 结果分析

### 准确率： 分类算法的评估之一

准确率等于预测正确的样本数除以总样本数。类别不均衡时，可以先和“始终预测最多类别”的基线比较，再查看各类别表现。

K 太小容易受个别噪声样本影响，K 太大可能模糊局部边界。用训练集内部的验证结果选择 K。

## 5、K-近邻总结

- 优点：
  - 规则直观。拟合时会保存训练数据，也可能建立搜索索引
- 缺点：
  - 懒惰算法，对测试样本分类时的计算量大，内存开销大
  - 必须指定K值，K值选择不当则分类精度不能保证
- 使用场景：小数据场景，几千～几万样本，具体场景具体业务去测试

# 模型选择与调优

## 学习目标

- 目标
  - 说明交叉验证过程
  - 说明超参数搜索过程
  - 应用GridSearchCV实现算法参数的调优
- 应用
  - Facebook签到位置预测调优

## 1、为什么需要交叉验证

交叉验证目的：**在训练集内重复验证，降低单次划分对参数选择的影响**

## 2、什么是交叉验证(cross validation)

以 5 折为例，把训练集分成 5 份，每轮用 4 份拟合、剩下 1 份验证。每份都验证一次后，求 5 个验证分数的平均值。测试集始终留出。

### 2.1 分析

我们之前知道数据分为训练集和测试集，但是**为了让从训练得到模型结果更加准确。**做以下处理

- 训练集：训练集+验证集
- 测试集：测试集

![交叉验证过程](<配图/%E4%BA%A4%E5%8F%89%E9%AA%8C%E8%AF%81%E8%BF%87%E7%A8%8B.png>)

### 问题：那么这个只是对于参数得出更好的结果，那么怎么选择或者调优参数呢？

### 3、超参数搜索-网格搜索(Grid Search)

通常情况下，**有很多参数是需要手动指定的（如k-近邻算法中的K值），这种叫超参数**。但是手动过程繁杂，所以需要对模型预设几种超参数组合。**每组超参数都采用交叉验证来进行评估。最后选出最优参数组合建立模型。**

![超参数](<配图/%E8%B6%85%E5%8F%82%E6%95%B0.png>)

### 3.1 模型选择与调优

`GridSearchCV` 对每组候选参数做交叉验证，默认会用选中的参数在整个训练集上重新拟合。

- `best_params_`：选中的参数。
- `best_score_`：该组合的平均验证分数。
- `cv_results_`：各组参数的验证结果。需要训练分数时可设 `return_train_score=True`。

## 4、Facebook签到位置预测K值调优

- 使用网格搜索估计器

沿用上节签到数据。把标准化放进流水线，每一折只使用当轮的训练样本估计缩放参数。

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=22)
search = GridSearchCV(
    knn, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9]},
    cv=cv, scoring="accuracy",
)
search.fit(X_train, y_train)
print("选中的 K：", search.best_params_)
print("平均验证准确率：", search.best_score_)
print("最终测试准确率：", search.score(X_test, y_test))
```

# 朴素贝叶斯算法

## 学习目标

- 目标
  - 说明条件概率与联合概率
  - 说明贝叶斯公式、以及特征独立的关系
  - 记忆贝叶斯公式
  - 知道拉普拉斯平滑系数
  - 应用贝叶斯公式实现概率的计算
- 应用
  - 20类新闻文章分类预测

## 1、 什么是朴素贝叶斯分类方法

![垃圾邮件分类](<配图/%E5%9E%83%E5%9C%BE%E9%82%AE%E4%BB%B6%E5%88%86%E7%B1%BB.png>)

![文章分类](<配图/%E6%96%87%E7%AB%A0%E5%88%86%E7%B1%BB.png>)

## 2、 概率基础

### 2.1 概率(Probability)定义

- 概率定义为一件事情发生的可能性 
  - 扔出一个硬币，结果头像朝上
  - 某天是晴天
- P(X) : 取值在\[0, 1\]

### 2.2 从样本计数理解概率

在讲这两个概率之前我们通过一个例子，来计算一些结果：

![计算概率](<配图/%E8%AE%A1%E7%AE%97%E6%A6%82%E7%8E%87.png>)

- 问题如下：

![概率问题](<配图/%E6%A6%82%E7%8E%87%E9%97%AE%E9%A2%98.png>)

可以从表中数出同时满足两个条件的样本，或只在满足其中一个条件的样本里计算比例。下面用联合概率和条件概率表示这两种问题。

### 2.3 条件概率与联合概率

- 联合概率 `P(A,B)` 表示 A 和 B 同时发生，一般有 `P(A,B)=P(A|B)P(B)`。
- 条件概率 `P(A|B)` 表示已知 B 发生时 A 发生的概率。
- A 与 B 独立时才有 `P(A,B)=P(A)P(B)`。朴素贝叶斯假设给定类别后，各特征条件独立。

**那么，我们知道了这些知识之后，继续回到我们的主题中。朴素贝叶斯如何分类，这个算法经常会用在文本分类，那就来看文章分类是一个什么样的问题？**

![文章分类引入](<配图/%E6%96%87%E7%AB%A0%E5%88%86%E7%B1%BB%E5%BC%95%E5%85%A5.png>)

这个了类似一个条件概率，那么仔细一想，给定文章其实相当于给定什么？结合前面我们将文本特征抽取的时候讲的？所以我们可以理解为

![文章分类引入2](<配图/%E6%96%87%E7%AB%A0%E5%88%86%E7%B1%BB%E5%BC%95%E5%85%A52.png>)

**但是这个公式怎么求？前面并没有参考例子，其实是相似的，我们可以使用贝叶斯公式去计算**

## 3、 贝叶斯公式

### 3.1 公式

![贝叶斯公式](<配图/%E8%B4%9D%E5%8F%B6%E6%96%AF%E5%85%AC%E5%BC%8F.png>)

**那么这个公式如果应用在文章分类的场景当中，我们可以这样看：**

![贝叶斯公式理解](<配图/%E8%B4%9D%E5%8F%B6%E6%96%AF%E5%85%AC%E5%BC%8F%E7%90%86%E8%A7%A3.png>)

公式分为三个部分：

- P(C)：每个文档类别的概率(某文档类别数／总文档数量)
- P(W│C)：给定类别下特征（被预测文档中出现的词）的概率
  - 计算方法：P(F1│C)=Ni/N （训练文档中去计算）
    - Ni为该F1词在C类别所有文档中出现的次数
    - N为所属类别C下的文档所有词出现的次数和
- P(F1,F2,…) 是观测词项的联合概率，也是比较不同类别时共同的分母

如果计算两个类别概率比较：

![概率前面比较大小](<配图/%E6%A6%82%E7%8E%87%E5%89%8D%E9%9D%A2%E6%AF%94%E8%BE%83%E5%A4%A7%E5%B0%8F.png>)

**所以我们只要比较前面的大小就可以，得出谁的概率大**

### 3.2 文章分类计算

- 假设我们从**训练数据集**得到如下信息

![分类计算例子](<配图/%E5%88%86%E7%B1%BB%E8%AE%A1%E7%AE%97%E4%BE%8B%E5%AD%90.png>)

比较同一篇文档的候选类别时，可用未归一化分数：类别先验 × 各词的条件概率。

- 科技：`(8/100) × (20/100) × (63/100) × (30/90) = 0.00336`。
- 娱乐：`(56/121) × (15/121) × (0/121) × (60/90) = 0`。

娱乐类训练样本没有出现“云计算”，乘积因此为零。

### 思考:我们计算出来某个概率为0，合适吗？

### 3.3 拉普拉斯平滑系数

拉普拉斯平滑把每个词的计数加 1，并把该类总词数加上词表大小。

![平滑系数公式](<配图/%E5%B9%B3%E6%BB%91%E7%B3%BB%E6%95%B0%E5%85%AC%E5%BC%8F.png>)

假设词表有 4 个词，娱乐类“云计算”的条件概率从 `0/121` 变为 `1/125`。该类别的分数约为 `(57/125) × (16/125) × (1/125) × (60/90) = 0.000311`。

### 3.4 API

- sklearn.naive\_bayes.MultinomialNB(alpha = 1.0)
  - 朴素贝叶斯分类
  - alpha：拉普拉斯平滑系数

## 4、案例：20类新闻分类

![新闻分类介绍](<配图/%E6%96%B0%E9%97%BB%E5%88%86%E7%B1%BB%E4%BB%8B%E7%BB%8D.png>)

### 4.1 分析

- 分割数据集
- tfidf进行的特征抽取
- 朴素贝叶斯预测

### 4.2 代码

先用已分词的四条短文本离线演示，观察预测输出。

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

demo = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
demo.fit(
    ["球队 比赛 进球", "联赛 球队 夺冠", "芯片 发布 手机", "手机 芯片 性能"],
    ["体育", "体育", "科技", "科技"],
)
print(demo.predict(["球队 进球", "芯片 性能"]).tolist())
```

20 类新闻使用数据集提供的训练、测试划分，首次运行需要下载数据。词表和 TF-IDF 权重都只从训练文本学习。

```python
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

remove = ("headers", "footers", "quotes")
train = fetch_20newsgroups(subset="train", remove=remove)
test = fetch_20newsgroups(subset="test", remove=remove)
news_model = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=1.0))
news_model.fit(train.data, train.target)
print("测试准确率：", news_model.score(test.data, test.target))
```

## 5、总结

- 优点：
  - 朴素贝叶斯模型发源于古典数学理论，有稳定的分类效率。
  - 对缺失数据不太敏感，算法也比较简单，常用于文本分类。
  - 分类准确度高，速度快
- 缺点：
  - 由于使用了样本属性独立性的假设，所以如果特征属性有关联时其效果不好

# 决策树

## 学习目标

- 目标
  - 说明信息熵的公式以及作用
  - 说明信息增益的公式作用
  - 应用信息增益实现计算特征的不确定性减少程度
  - 了解决策树的三种算法实现
- 应用
  - 泰坦尼克号乘客生存预测

## 1、认识决策树

决策树思想的来源非常朴素，程序设计中的条件分支结构就是if-then结构，最早的决策树就是利用这类结构分割数据的一种分类学习方法

怎么理解这句话？通过一个对话例子

![相亲对话](<配图/%E7%9B%B8%E4%BA%B2%E5%AF%B9%E8%AF%9D.png>)

想一想这个女生为什么把年龄放在最上面判断！！！！！！！！！

## 2、决策树分类原理详解

为了更好理解决策树具体怎么分类的，我们通过一个问题例子？

![银行贷款数](<配图/%E9%93%B6%E8%A1%8C%E8%B4%B7%E6%AC%BE%E6%95%B0%E6%8D%AE.png>)

#### 问题：如何对这些客户进行分类预测？你是如何去划分？

有可能你的划分是这样的

![贷款划分1](<配图/%E8%B4%B7%E6%AC%BE%E5%88%92%E5%88%861.png>)

那么我们怎么知道这些特征哪个更好放在最上面，那么决策树的真是划分是这样的

![贷款划分2](<配图/%E8%B4%B7%E6%AC%BE%E5%88%92%E5%88%862.png>)

## 2.1 原理

- 信息熵、信息增益等

**需要用到信息论的知识！！！问题：通过例子引入信息熵**

### 2.2 信息熵

那来玩个猜测游戏，猜猜这32支球队那个是冠军。并且猜测错误付出代价。每猜错一次给一块钱，告诉我是否猜对了，那么我需要掏多少钱才能知道谁是冠军？ （前提是：不知道任意球队的信息、历史比赛记录、实力等）

![足球队](<配图/%E8%B6%B3%E7%90%83%E9%98%9F.png>)

**为了使代价最小，可以使用二分法猜测：**

我可以把球编上号，从1到32，然后提问：冠 军在1-16号吗？依次询问，只需要五次，就可以知道结果。

![二分法猜测](<配图/%E4%BA%8C%E5%88%86%E6%B3%95%E7%8C%9C%E6%B5%8B.png>)

我们来看这个式子：

- 32支球队，log32=5**比特**
- 64支球队，log64=6**比特**

![香农](<配图/%E9%A6%99%E5%86%9C.png>)

**香农指出，它的准确信息量应该是，p为每个球队获胜的概率（假设概率相等，都为1/32），我们不用钱去衡量这个代价了，香浓指出用比特**：

```text
H = -(p1logp1 + p2logp2 + ... + p32log32) = - log32
```

#### 2.2.1 信息熵的定义

- H的专业术语称之为信息熵，单位为比特。

![信息熵公式](<配图/%E4%BF%A1%E6%81%AF%E7%86%B5%E5%85%AC%E5%BC%8F.png>)

“谁是世界杯冠军”的信息量应该比5比特少，特点（重要）：

- 当这32支球队夺冠的几率相同时，对应的信息熵等于5比特
- 只要概率发生任意变化，信息熵都比5比特大

#### 2.2.2 总结（重要）

- 信息和消除不确定性是相联系的

当我们得到的额外信息（球队历史比赛情况等等）越多的话，那么我们猜测的代价越小（猜测的不确定性减小）

#### 问题： 回到我们前面的贷款案例，怎么去划分？可以利用当得知某个特征（比如是否有房子）之后，我们能够减少的不确定性大小。越大我们可以认为这个特征很重要。那怎么去衡量减少的不确定性大小呢？

### 2.3 决策树的划分依据之一------信息增益

#### 2.3.1 定义与公式

特征A对训练数据集D的信息增益g(D,A),定义为集合D的信息熵H(D)与特征A给定条件下D的信息条件熵H(D\|A)之差，即公式为：

![信息增益公式](<配图/%E4%BF%A1%E6%81%AF%E5%A2%9E%E7%9B%8A%E5%85%AC%E5%BC%8F.png>)

公式的详细解释：

![信息增益公式详解](<配图/%E4%BF%A1%E6%81%AF%E5%A2%9E%E7%9B%8A%E5%85%AC%E5%BC%8F%E8%AF%A6%E8%A7%A3.png>)

> 注：信息增益表示得知特征X的信息而息的不确定性减少的程度使得类Y的信息熵减少的程度

#### 2.3.2 贷款特征重要计算

![银行贷款数](<配图/%E9%93%B6%E8%A1%8C%E8%B4%B7%E6%AC%BE%E6%95%B0%E6%8D%AE.png>)

- 我们以年龄特征来计算：

```text
1、g(D, 年龄) = H(D) -H(D|年龄) = 0.971-[5/15H(青年)+5/15H(中年)+5/15H(老年]

2、H(D) = -(6/15log(6/15)+9/15log(9/15))=0.971

3、H(青年) = -(3/5log(3/5) +2/5log(2/5))
H(中年)=-(3/5log(3/5) +2/5log(2/5))
H(老年)=-(4/5og(4/5)+1/5log(1/5))
```

我们以A1、A2、A3、A4代表年龄、有工作、有自己的房子和贷款情况。最终计算的结果g(D, A1) = 0.313, g(D, A2) = 0.324, g(D, A3) = 0.420,g(D, A4) = 0.363。所以我们选择A3 作为划分的第一个特征。这样我们就可以一棵树慢慢建立

### 2.4 决策树的三种算法实现

当然决策树的原理不止信息增益这一种，还有其他方法。但是原理都类似，我们就不去举例计算。

- ID3
  - 信息增益 最大的准则
- C4.5
  - 信息增益比 最大的准则
- CART
  - 分类树: 基尼系数 最小的准则 在sklearn中可以选择划分的默认原则
  - 每次作二叉划分，按划分后子节点的加权不纯度评价候选划分

### 2.5 决策树API

- class sklearn.tree.DecisionTreeClassifier(criterion=’gini’, max\_depth=None,random\_state=None)
  - 决策树分类器
  - criterion:默认是’gini’系数，也可以选择信息增益的熵’entropy’
  - max\_depth:树的深度大小
  - random\_state:随机数种子
- **其中会有些超参数：max\_depth:树的深度大小**
  - 其它超参数我们会结合随机森林讲解

## 3、案例：泰坦尼克号乘客生存预测

- 泰坦尼克号数据

用配套的 `data/titanic.csv` 练习：根据船舱等级、年龄和性别预测乘客是否生还。年龄存在缺失，需要先从训练集计算填充值。

![泰坦尼克号数据](<配图/%E6%B3%B0%E5%9D%A6%E5%B0%BC%E5%85%8B%E5%8F%B7%E6%95%B0%E6%8D%AE.png>)

### 3.1 分析

先划分数据，再对年龄用中位数补缺，对类别做独热编码。所有步骤放进一条流水线，测试数据可以直接交给它预测。

### 3.2 代码

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

titanic = pd.read_csv("data/titanic.csv")
X = titanic[["age", "pclass", "sex"]]
y = titanic["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=22
)
preprocess = ColumnTransformer([
    ("age", SimpleImputer(strategy="median"), ["age"]),
    ("category", OneHotEncoder(handle_unknown="ignore"), ["pclass", "sex"]),
])
tree_model = make_pipeline(
    preprocess, DecisionTreeClassifier(max_depth=4, random_state=22)
)
tree_model.fit(X_train, y_train)
print("测试准确率：", tree_model.score(X_test, y_test))
```

### 3.3 保存树的结构到dot文件

可选练习：按模型实际使用的列名导出树。安装 Graphviz 后，在本地用 `dot -Tpng titanic_tree.dot -o titanic_tree.png` 查看。

```python
from sklearn.tree import export_graphviz

features = tree_model.named_steps["columntransformer"].get_feature_names_out()
tree = tree_model.named_steps["decisiontreeclassifier"]
export_graphviz(tree, out_file="titanic_tree.dot", feature_names=features)
```

## 4、 决策树总结

- 优点：
  - 简单的理解和解释，树木可视化。
- 缺点：
  - **决策树学习者可以创建不能很好地推广数据的过于复杂的树，这被称为过拟合。**
- 改进：
  - 减枝cart算法(决策树API当中已经实现，随机森林参数调优有相关介绍)
  - **随机森林**

**注：企业重要决策，由于决策树很好的分析能力，在决策过程应用较多， 可以选择特征**

# 集成学习方法之随机森林

## 学习目标

- 目标
  - 说名随机森林每棵决策树的建立过程
  - 知道为什么需要随机有放回(Bootstrap)的抽样
  - 说明随机森林的超参数
- 应用
  - 泰坦尼克号乘客生存预测

## 1、 什么是集成学习方法

集成学习把多个模型的结果合起来。模型效果需要在留出的数据上评估。

## 2、 什么是随机森林

随机森林由多棵决策树组成。多数投票便于理解组合预测的直觉。scikit-learn 的分类随机森林会平均各树的类别概率，再选择平均概率最大的类别。

![随机森林](<配图/%E9%9A%8F%E6%9C%BA%E6%A3%AE%E6%9E%97.png>)

例如, 如果你训练了5个树, 其中有4个树的结果是True, 1个数的结果是False, 那么最终投票结果就是True

![投票](<配图/%E6%8A%95%E7%A5%A8.png>)

## 3、 随机森林原理过程

训练每棵树时，通常会从训练集有放回地抽样。同一个样本可能重复出现，不同树的样本也可以重叠。每个节点寻找划分时，再从随机选出的候选特征中比较。两种随机性都能让各树学到不同的划分。

### 3.2 API

- `n_estimators`：树的数量。
- `max_depth`：树的最大深度。
- `max_features="sqrt"`：每次划分考虑约总特征数平方根个候选特征。
- `bootstrap=True`：训练每棵树时有放回地抽样。

### 3.3 代码

沿用泰坦尼克号的同一数据划分，对比两个预先设定的模型。

### 3.3 代码

```python
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

forest = make_pipeline(
    clone(preprocess),
    RandomForestClassifier(n_estimators=100, max_depth=5, random_state=22),
)
forest.fit(X_train, y_train)
print("决策树测试准确率：", tree_model.score(X_test, y_test))
print("随机森林测试准确率：", forest.score(X_test, y_test))
```

## 4、总结

多棵树通常比一棵很深的树更稳定，也会增加计算量。若需调整树数或深度，在训练集内做交叉验证。

# 总结

- K 近邻按距离找邻居，先检查特征尺度，再用训练集验证 K。
- 朴素贝叶斯结合类别先验和词项条件概率判断类别。
- 决策树通过一系列划分预测，随机森林综合多棵树的结果。
- 预处理参数与模型参数都在训练数据上拟合，最终测试集留出。

# 每日作业

1. 写出分类器从训练到评估的步骤，说明 `fit` 用哪部分数据。
2. 说明信息增益和基尼不纯度在树的划分中起什么作用。
3. 用 K 近邻预测鸢尾花。在训练集内部比较 K 为 1、3、5 时的效果，报告选中的 K、平均验证准确率和最终测试准确率。

### 参考答案

1. 划分数据后，在训练集拟合转换器和模型。选定模型后用测试集评估。
2. 信息增益和基尼准则都可衡量一次划分能否使子节点更纯，分别考察熵和基尼不纯度的下降。
3. 可以沿用本课的缩放流水线和网格搜索，换成鸢尾花的训练集和题目给出的 K。
