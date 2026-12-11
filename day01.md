# 机器学习概述

学完本节，你可以：

- 从一个例子中指出样本、特征和目标。
- 判断任务属于分类、回归还是聚类。
- 说出训练集和测试集的用途。

# 1.1 人工智能概述

## 1.1.1 机器学习与人工智能、深度学习

![人工智能范围](<配图/%E4%BA%BA%E5%B7%A5%E6%99%BA%E8%83%BD%E8%8C%83%E5%9B%B4.png>)

机器学习是实现人工智能的一类方法。深度学习是机器学习的一个分支，使用多层神经网络从数据中学习。

> 1956 年达特茅斯研讨会是人工智能研究领域的重要起点。

## 1.1.2 机器学习、深度学习能做些什么

给一张图片判断里面是猫还是狗，给一套房屋的资料估计成交价，这两个问题都可以用机器学习解决。接下来沿用这两个例子。

![](<配图/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E5%BA%94%E7%94%A8%E5%9C%BA%E6%99%AF.png>)

# 1.2 什么是机器学习

## 1.2.1 定义

机器学习从**数据**中学习规律，可以用这些规律预测新样本的结果，也可以发现数据中的结构。

## 1.2.2 解释

![机器学习定义](<配图/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E5%AE%9A%E4%B9%89.png>)

- 我们人从大量的日常经验中归纳规律，当面临新的问题的时候，就可以利用以往总结的规律去分析现实状况，采取最佳策略。

![](<配图/%E7%8C%AB%E7%8B%97.png>)

- 从数据（大量的猫和狗的图片）中自动分析获得模型（辨别猫和狗的规律），从而使机器拥有识别猫和狗的能力。

![](<配图/%E6%88%BF%E5%B1%8B%E4%BB%B7%E6%A0%BC.png>)

- 从数据（房屋的各种信息）中自动分析获得模型（判断房屋价格的规律），从而使机器拥有预测房屋价格的能力。

**从历史数据当中获得规律？这些历史数据是怎么的格式？**

## 1.2.3 数据集构成

以预测房价为例，每行是一套房，也就是一个**样本**。

| 面积（平方米） | 房间数 | 成交价（万元） |
|---:|---:|---:|
| 60 | 2 | 120 |
| 85 | 3 | 175 |
| 105 | 3 | 220 |

面积和房间数是特征，合起来记为 `X`。成交价是目标，记为 `y`。

# 1.3 机器学习算法分类

### 分析1.2中的例子：

![](<配图/%E7%8C%AB%E7%8B%97.png>)

- 特征值：猫/狗的图片；目标值：猫/狗-类别
  - 分类问题

![](<配图/%E6%88%BF%E5%B1%8B%E4%BB%B7%E6%A0%BC.png>)

- 特征值：房屋的各个属性信息；目标值：房屋价格-连续型数据
  - 回归问题

![](<配图/%E6%97%A0%E7%9B%91%E7%9D%A3%E5%AD%A6%E4%B9%A0.png>)

- 特征值：人物的各个属性信息；目标值：无
  - 无监督学习

## 1.3.1 总结

![监督学习无监督学习区别](<配图/%E7%9B%91%E7%9D%A3%E5%AD%A6%E4%B9%A0%E6%97%A0%E7%9B%91%E7%9D%A3%E5%AD%A6%E4%B9%A0%E5%8C%BA%E5%88%AB.png>)

## 1.3.2 练习

判断下列任务属于分类、回归还是聚类。

1. 预测明天气温是多少摄氏度。
2. 预测明天是晴、阴还是雨。
3. 预测照片中人物的具体年龄。如果改为预测年龄段，任务会怎么变？
4. 根据购物记录自动给顾客分组。

**参考答案**

1. 回归。
2. 分类。
3. 预测具体年龄是回归，预测年龄段是分类。
4. 聚类。

## 1.3.3 机器学习算法分类

- **监督学习(supervised learning)（预测）**
  - 定义：输入数据是由输入特征值和目标值所组成。预测数值的问题通常属于回归，预测预先定义的类别属于分类。
  - **分类 k-近邻算法、贝叶斯分类、决策树与随机森林、逻辑回归、神经网络**
  - **回归 线性回归、岭回归**
- **无监督学习(unsupervised learning)**
  - 定义：输入数据是由输入特征值所组成。
  - **聚类 k-means**

# 1.4 机器学习开发流程

![](<配图/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E5%BC%80%E5%8F%91%E6%B5%81%E7%A8%8B.png>)

- 流程图：

![开发流程](<配图/%E5%BC%80%E5%8F%91%E6%B5%81%E7%A8%8B.png>)

以房价预测为例，先明确要预测成交价，再整理历史数据、划分训练集和测试集、训练模型，最后用测试集评估预测效果。

# 1.5 学习框架和资料介绍

## 1.5.1 机器学习库与框架

![框架](<配图/%E6%A1%86%E6%9E%B6.png>)

## 1.5.2 书籍资料

![学习书籍](<配图/%E5%AD%A6%E4%B9%A0%E4%B9%A6%E7%B1%8D.png>)

## 1.5.3 提深内功

![深度学习](<配图/%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0.png>)

# 特征工程

```
了解特征工程在机器学习当中的重要性
应用sklearn实现特征预处理
应用sklearn实现特征抽取
应用sklearn实现特征选择
应用PCA实现特征的降维
```

# 2.1 数据集

### 2.1.1 可用数据集

![](<配图/%E5%8F%AF%E7%94%A8%E6%95%B0%E6%8D%AE%E9%9B%86.png>)

Kaggle网址：[https://www.kaggle.com/datasets](<https://www.kaggle.com/datasets>)

UCI数据集网址： [http://archive.ics.uci.edu/ml/](<http://archive.ics.uci.edu/ml/>)

scikit-learn网址：[http://scikit-learn.org/stable/datasets/index.html#datasets](<http://scikit-learn.org/stable/datasets/index.html>)

#### 1 Scikit-learn工具介绍

![scikitlearn](<配图/scikitlearn.png>)

- Python语言的机器学习工具
- Scikit-learn包括许多知名的机器学习算法的实现
- Scikit-learn文档完善，容易上手，丰富的API

#### 2 安装

```bash
python -m pip install scikit-learn pandas scipy jieba
```

安装好之后可以通过以下命令查看是否安装成功

```python
import sklearn
```

- 注：安装scikit-learn需要Numpy, Scipy等库

#### 3 Scikit-learn包含的内容

![scikitlearn接口](<配图/scikitlearn%E6%8E%A5%E5%8F%A3.png>)

- 分类、聚类、回归
- 特征工程
- 模型选择、调优

### 2.1.2 sklearn数据集

#### 1 scikit-learn数据集API介绍

- sklearn.datasets
  - 加载获取流行数据集
  - datasets.load\_\*()
    - 获取小规模数据集，数据包含在datasets里
  - datasets.fetch\_\*(data\_home=None)
    - 获取大规模数据集，需要从网络上下载，函数的第一个参数是data\_home，表示数据集下载的目录,默认是 \~/scikit\_learn\_data/

#### 2 sklearn小数据集

- sklearn.datasets.load\_iris()

   加载并返回鸢尾花数据集

![](<配图/%E9%B8%A2%E5%B0%BE%E8%8A%B1%E6%95%B0%E6%8D%AE%E9%9B%86.png>)

想练习回归时，可以试用 scikit-learn 自带的 `load_diabetes()`。

#### 3 sklearn大数据集

- sklearn.datasets.fetch\_20newsgroups(data\_home=None,subset=‘train’)
  - subset：'train'或者'test'，'all'，可选，选择要加载的数据集。
  - 训练集的“训练”，测试集的“测试”，两者的“全部”

#### 4 sklearn数据集的使用

- 以鸢尾花数据集为例：

   ![](<配图/%E9%B8%A2%E5%B0%BE%E8%8A%B1%E6%95%B0%E6%8D%AE%E9%9B%86%E4%BD%BF%E7%94%A8.png>)

`load_iris()` 返回一个类似字典的 `Bunch`。其中 `data` 是特征矩阵，`target` 是类别标签，`feature_names` 和 `target_names` 是特征名和类别名。

```python
from sklearn.datasets import load_iris

iris = load_iris()
print(iris.data.shape, iris.target.shape)  # (150, 4) (150,)
print(iris.feature_names)
print(iris.target_names)
```

**思考：拿到的数据是否全部都用来训练一个模型？**

### 2.1.3 数据集的划分

机器学习一般的数据集会划分为两个部分：

- 训练数据：用于训练，**构建模型**
- 测试数据：在模型检验时使用，用于**评估模型是否有效**

本例用约 75% 的样本训练，留约 25% 做测试。相同输入和随机种子可以复现划分。`stratify=y` 让两组尽量维持原有的类别比例。

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=22, stratify=y
)
print(X_train.shape, X_test.shape)  # (112, 4) (38, 4)
print(np.bincount(y_train), np.bincount(y_test))
```

# 2.2 特征工程介绍

## 2.2.1 为什么需要特征工程(Feature Engineering)

模型使用输入特征来找规律。预测房价时，面积和朝向是可能有用的特征，需要先把它们表示成模型可用的数据。

## 2.2.2 什么是特征工程

特征工程是使用**专业背景知识和技巧处理数据**，**使得特征能在机器学习算法上发挥更好的作用的过程**。

- 意义：会直接影响机器学习的效果

## 2.2.3 特征工程的位置与数据处理的比较

![特征工程过程](<配图/%E7%89%B9%E5%BE%81%E5%B7%A5%E7%A8%8B%E8%BF%87%E7%A8%8B.png>)

沿用房屋表来看三种操作。

- **特征提取**：把“朝南”“朝北”转换成数字列。
- **特征预处理**：调整面积等数值列的尺度。
- **特征降维**：挑出部分原列，或把多列组合成较少的新列。

# 2.3 特征提取

## 学习目标

- 目标
  - 应用DictVectorizer实现对类别特征进行数值化、离散化
  - 应用CountVectorizer实现对文本特征进行数值化
  - 应用TfidfVectorizer实现对文本特征进行数值化
  - 说出两种文本特征提取的方式区别
- 应用
  - 无

什么是特征提取呢？

![文本特征提取图](<配图/%E6%96%87%E6%9C%AC%E7%89%B9%E5%BE%81%E6%8F%90%E5%8F%96%E5%9B%BE.png>)

![字典特征提取图](<配图/%E5%AD%97%E5%85%B8%E7%89%B9%E5%BE%81%E6%8F%90%E5%8F%96%E5%9B%BE.png>)

## 2.3.1 特征提取

### 1 将任意数据（如文本或图像）转换为可用于机器学习的数字特征

> 注：特征值化是为了计算机更好的去理解数据

- 字典特征提取(特征离散化)
- 文本特征提取
- 图像特征提取（深度学习将介绍）

### 2 特征提取API

```python
sklearn.feature_extraction
```

## 2.3.2 字典特征提取

**作用：对字典数据进行特征值化**

- sklearn.feature\_extraction.DictVectorizer(sparse=True,…)
  - DictVectorizer.fit\_transform(X) X:字典或者包含字典的迭代器返回值：返回sparse矩阵
  - DictVectorizer.inverse\_transform(X) X:array数组或者sparse矩阵 返回值:转换之前数据格式
  - DictVectorizer.get\_feature\_names() 返回类别名称

### 1 应用

我们对以下数据进行特征提取

```text
[{'city': '北京','temperature':100}
{'city': '上海','temperature':60}
{'city': '深圳','temperature':30}]
```

![dictvec结果](<配图/dictvec%E7%BB%93%E6%9E%9C.png>)

### 2 流程分析

- 实例化类DictVectorizer
- 调用fit\_transform方法输入数据并转换（注意返回格式）

```python
from sklearn.feature_extraction import DictVectorizer

def dict_demo():
    """
    对字典类型的数据进行特征抽取
    :return: None
    """
    data = [{'city': '北京','temperature':100}, {'city': '上海','temperature':60}, {'city': '深圳','temperature':30}]
    # 1、实例化一个转换器类
    transfer = DictVectorizer(sparse=False)
    # 2、调用fit_transform
    data = transfer.fit_transform(data)
    print("特征名字：\n", transfer.get_feature_names_out().tolist())
    print("返回的结果:\n", data)

    return None
```

注意观察没有加上sparse=False参数的结果

```text
返回的结果:
   (0, 1)    1.0
  (0, 3)    100.0
  (1, 0)    1.0
  (1, 3)    60.0
  (2, 2)    1.0
  (2, 3)    30.0
特征名字：
 ['city=上海', 'city=北京', 'city=深圳', 'temperature']
```

稀疏表示只记录非零值。这个小例子用 `sparse=False` 展开矩阵，方便核对每一列。词表很大时通常保留稀疏格式：

```text
返回的结果:
 [[   0.    1.    0.  100.]
 [   1.    0.    0.   60.]
 [   0.    0.    1.   30.]]
特征名字：
 ['city=上海', 'city=北京', 'city=深圳', 'temperature']
```

之前在学习pandas中的离散化的时候，也实现了类似的效果。

我们把这个处理数据的技巧叫做”one-hot“编码：

![onehot](<配图/onehot.png>)

转化为：

![onehot1](<配图/onehot1.png>)

### 2.3 总结

**对于特征当中存在类别信息的我们都会做one-hot编码处理**

## 2.3.3 文本特征提取

**作用：对文本数据进行特征值化**

- **sklearn.feature\_extraction.text.CountVectorizer(stop\_words=None)**

  
  - 返回词频矩阵

- CountVectorizer.fit\_transform(X) X:文本或者包含文本字符串的可迭代对象 返回值：返回sparse矩阵
- CountVectorizer.inverse\_transform(X) X:array数组或者sparse矩阵 返回值:转换之前数据格
- CountVectorizer.get\_feature\_names() 返回值:单词列表

- **sklearn.feature\_extraction.text.TfidfVectorizer**

### 1 应用

我们对以下数据进行特征提取

```python
["life is short,i like python",
"life is too long,i dislike python"]
```

![countvec结果](<配图/countvec%E7%BB%93%E6%9E%9C.png>)

### 2 流程分析

- 实例化类CountVectorizer
- 调用fit\_transform方法输入数据并转换 （注意返回格式，利用toarray()进行sparse矩阵转换array数组）

```python
from sklearn.feature_extraction.text import CountVectorizer

def text_count_demo():
    """
    对文本进行特征抽取，countvetorizer
    :return: None
    """
    data = ["life is short,i like like python", "life is too long,i dislike python"]
    # 1、实例化一个转换器类
    # transfer = CountVectorizer(sparse=False)
    transfer = CountVectorizer()
    # 2、调用fit_transform
    data = transfer.fit_transform(data)
    print("文本特征抽取的结果：\n", data.toarray())
    print("返回特征名字：\n", transfer.get_feature_names_out().tolist())

    return None
```

返回结果：

```text
文本特征抽取的结果：
 [[0 1 1 2 0 1 1 0]
 [1 1 1 0 1 1 0 1]]
返回特征名字：
 ['dislike', 'is', 'life', 'like', 'long', 'python', 'short', 'too']
```

### 问题:如果我们将数据替换成中文？

```python
"人生苦短，我喜欢Python" "生活太长久，我不喜欢Python"
```

那么最终得到的结果是

![不支持单个中文字](<配图/%E4%B8%8D%E6%94%AF%E6%8C%81%E5%8D%95%E4%B8%AA%E4%B8%AD%E6%96%87%E5%AD%97.png>)

默认规则识别至少包含两个字符的词元。中文句子通常没有用空格隔开词，所以先用 jieba 切词，再交给向量器。若要保留切分出的单字，可以调整词元规则。

### 3 jieba分词处理

- jieba.cut()
  - 返回词语组成的生成器

需要安装下jieba库

```bash
python -m pip install jieba
```

先沿用两个短句，看清切词、词表和计数矩阵，再进入较长的文本案例。

```python
import jieba
from sklearn.feature_extraction.text import CountVectorizer

sentences = ["人生苦短，我喜欢Python", "生活太长久，我不喜欢Python"]
tokens = [" ".join(jieba.cut(sentence)) for sentence in sentences]
vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
counts = vectorizer.fit_transform(tokens)
print(tokens)
print(vectorizer.get_feature_names_out().tolist())
print(counts.toarray())
```

### 4 案例分析

对以下三句话进行特征值化

```text
今天很残酷，明天更残酷，后天很美好，
但绝对大部分是死在明天晚上，所以每个人不要放弃今天。

我们看到的从很远星系来的光是在几百万年之前发出的，
这样当我们看到宇宙时，我们是在看它的过去。

如果只用一种方式了解某样事物，你就不会真正了解它。
了解事物真正含义的秘密取决于如何将其与我们所了解的事物相联系。
```

- 分析
  - 准备句子，利用jieba.cut进行分词
  - 实例化CountVectorizer
  - 将分词结果变成字符串当作fit\_transform的输入值

![三段中文结果](<配图/%E4%B8%89%E6%AE%B5%E4%B8%AD%E6%96%87%E7%BB%93%E6%9E%9C.png>)

```python
from sklearn.feature_extraction.text import CountVectorizer
import jieba

def cut_word(text):
    """
    对中文进行分词
    "我爱北京天安门"————>"我 爱 北京 天安门"
    :param text:
    :return: text
    """
    # 用结巴对中文字符串进行分词
    text = " ".join(list(jieba.cut(text)))

    return text

def text_chinese_count_demo2():
    """
    对中文进行特征抽取
    :return: None
    """
    data = ["一种还是一种今天很残酷，明天更残酷，后天很美好，但绝对大部分是死在明天晚上，所以每个人不要放弃今天。",
            "我们看到的从很远星系来的光是在几百万年之前发出的，这样当我们看到宇宙时，我们是在看它的过去。",
            "如果只用一种方式了解某样事物，你就不会真正了解它。了解事物真正含义的秘密取决于如何将其与我们所了解的事物相联系。"]
    # 将原始数据转换成分好词的形式
    text_list = []
    for sent in data:
        text_list.append(cut_word(sent))
    print(text_list)

    # 1、实例化一个转换器类
    # transfer = CountVectorizer(sparse=False)
    transfer = CountVectorizer()
    # 2、调用fit_transform
    data = transfer.fit_transform(text_list)
    print("文本特征抽取的结果：\n", data.toarray())
    print("返回特征名字：\n", transfer.get_feature_names_out().tolist())

    return None
```

返回结果：

```text
Building prefix dict from the default dictionary ...
Dumping model to file cache /var/folders/mz/tzf2l3sx4rgg6qpglfb035_r0000gn/T/jieba.cache
Loading model cost 1.032 seconds.
['一种 还是 一种 今天 很 残酷 ， 明天 更 残酷 ， 后天 很 美好 ， 但 绝对 大部分 是 死 在 明天 晚上 ， 所以 每个 人 不要 放弃 今天 。', '我们 看到 的 从 很 远 星系 来 的 光是在 几百万年 之前 发出 的 ， 这样 当 我们 看到 宇宙 时 ， 我们 是 在 看 它 的 过去 。', '如果 只用 一种 方式 了解 某样 事物 ， 你 就 不会 真正 了解 它 。 了解 事物 真正 含义 的 秘密 取决于 如何 将 其 与 我们 所 了解 的 事物 相 联系 。']
Prefix dict has been built succesfully.
文本特征抽取的结果：
 [[2 0 1 0 0 0 2 0 0 0 0 0 1 0 1 0 0 0 0 1 1 0 2 0 1 0 2 1 0 0 0 1 1 0 0 1 0]
 [0 0 0 1 0 0 0 1 1 1 0 0 0 0 0 0 0 1 3 0 0 0 0 1 0 0 0 0 2 0 0 0 0 0 1 0 1]
 [1 1 0 0 4 3 0 0 0 0 1 1 0 1 0 1 1 0 1 0 0 1 0 0 0 1 0 0 0 2 1 0 0 1 0 0 0]]
返回特征名字：
 ['一种', '不会', '不要', '之前', '了解', '事物', '今天', '光是在', '几百万年', '发出', '取决于', '只用', '后天', '含义', '大部分', '如何', '如果', '宇宙', '我们', '所以', '放弃', '方式', '明天', '星系', '晚上', '某样', '残酷', '每个', '看到', '真正', '秘密', '绝对', '美好', '联系', '过去', '还是', '这样']
```

**但如果把这样的词语特征用于分类，会出现什么问题？**

请看问题：

![词语占比](<配图/%E8%AF%8D%E8%AF%AD%E5%8D%A0%E6%AF%94.png>)

**该如何处理某个词或短语在多篇文章中出现的次数高这种情况**

### 5 Tf-idf文本特征提取

- TF-IDF的主要思想是：如果**某个词或短语在一篇文章中出现的概率高，并且在其他文章中很少出现**，则认为此词或者短语具有很好的类别区分能力，适合用来分类。
- **TF-IDF作用：用以评估一字词对于一个文件集或一个语料库中的其中一份文件的重要程度。**

例如三篇短文分别是“葡萄 葡萄 水果”“苹果 水果”“香蕉 水果”。“水果”每篇都有，“葡萄”只集中在第一篇。给一个词加权时，既看它在这篇出现多少次，也看它在多少篇文档里出现。

#### 5.1 公式

- 词频（term frequency，tf）指的是某一个给定的词语在该文件中出现的频率
- 逆文档频率（inverse document frequency，IDF）衡量一个词在文档集合中有多罕见。某一特定词语的idf，可以**由总文件数目除以包含该词语之文件的数目，再将得到的商取以10为底的对数得到**

![tfidf公式](<配图/tfidf%E5%85%AC%E5%BC%8F.png>)

最终得出结果可以理解为重要程度。

一篇文章有 100 个词，“非常”出现 5 次，词频是 0.05。若 1000 万篇文档中有 1000 篇包含它，按简化公式，IDF 是 log₁₀(10 000 000 ÷ 1000) = 4，TF-IDF 是 0.20。

下面的 `TfidfVectorizer` 默认使用平滑和 L2 归一化，数值与简化手算会有差异。

#### 5.2 案例

```python
from sklearn.feature_extraction.text import TfidfVectorizer
import jieba

def cut_word(text):
    """
    对中文进行分词
    "我爱北京天安门"————>"我 爱 北京 天安门"
    :param text:
    :return: text
    """
    # 用结巴对中文字符串进行分词
    text = " ".join(list(jieba.cut(text)))

    return text

def text_chinese_tfidf_demo():
    """
    对中文进行特征抽取
    :return: None
    """
    data = ["一种还是一种今天很残酷，明天更残酷，后天很美好，但绝对大部分是死在明天晚上，所以每个人不要放弃今天。",
            "我们看到的从很远星系来的光是在几百万年之前发出的，这样当我们看到宇宙时，我们是在看它的过去。",
            "如果只用一种方式了解某样事物，你就不会真正了解它。了解事物真正含义的秘密取决于如何将其与我们所了解的事物相联系。"]
    # 将原始数据转换成分好词的形式
    text_list = []
    for sent in data:
        text_list.append(cut_word(sent))
    print(text_list)

    # 1、实例化一个转换器类
    # transfer = CountVectorizer(sparse=False)
    transfer = TfidfVectorizer(stop_words=['一种', '不会', '不要'])
    # 2、调用fit_transform
    data = transfer.fit_transform(text_list)
    print("文本特征抽取的结果：\n", data.toarray())
    print("返回特征名字：\n", transfer.get_feature_names_out().tolist())

    return None
```

返回结果：

```text
Building prefix dict from the default dictionary ...
Loading model from cache /var/folders/mz/tzf2l3sx4rgg6qpglfb035_r0000gn/T/jieba.cache
Loading model cost 0.856 seconds.
Prefix dict has been built succesfully.
['一种 还是 一种 今天 很 残酷 ， 明天 更 残酷 ， 后天 很 美好 ， 但 绝对 大部分 是 死 在 明天 晚上 ， 所以 每个 人 不要 放弃 今天 。', '我们 看到 的 从 很 远 星系 来 的 光是在 几百万年 之前 发出 的 ， 这样 当 我们 看到 宇宙 时 ， 我们 是 在 看 它 的 过去 。', '如果 只用 一种 方式 了解 某样 事物 ， 你 就 不会 真正 了解 它 。 了解 事物 真正 含义 的 秘密 取决于 如何 将 其 与 我们 所 了解 的 事物 相 联系 。']
文本特征抽取的结果：
 [[ 0.          0.          0.          0.43643578  0.          0.          0.
   0.          0.          0.21821789  0.          0.21821789  0.          0.
   0.          0.          0.21821789  0.21821789  0.          0.43643578
   0.          0.21821789  0.          0.43643578  0.21821789  0.          0.
   0.          0.21821789  0.21821789  0.          0.          0.21821789
   0.        ]
 [ 0.2410822   0.          0.          0.          0.2410822   0.2410822
   0.2410822   0.          0.          0.          0.          0.          0.
   0.          0.2410822   0.55004769  0.          0.          0.          0.
   0.2410822   0.          0.          0.          0.          0.48216441
   0.          0.          0.          0.          0.          0.2410822
   0.          0.2410822 ]
 [ 0.          0.644003    0.48300225  0.          0.          0.          0.
   0.16100075  0.16100075  0.          0.16100075  0.          0.16100075
   0.16100075  0.          0.12244522  0.          0.          0.16100075
   0.          0.          0.          0.16100075  0.          0.          0.
   0.3220015   0.16100075  0.          0.          0.16100075  0.          0.
   0.        ]]
返回特征名字：
 ['之前', '了解', '事物', '今天', '光是在', '几百万年', '发出', '取决于', '只用', '后天', '含义', '大部分', '如何', '如果', '宇宙', '我们', '所以', '放弃', '方式', '明天', '星系', '晚上', '某样', '残酷', '每个', '看到', '真正', '秘密', '绝对', '美好', '联系', '过去', '还是', '这样']
```

### 6 Tf-idf的重要性

**分类机器学习算法进行文章分类中前期数据处理方式**

# 2.4 特征预处理

## 学习目标

- 目标
  - 了解数值型数据、类别型数据特点
  - 应用MinMaxScaler实现对特征数据进行归一化
  - 应用StandardScaler实现对特征数据进行标准化
- 应用
  - 无

什么是特征预处理？

![特征预处理图](<配图/%E7%89%B9%E5%BE%81%E9%A2%84%E5%A4%84%E7%90%86%E5%9B%BE.png>)

## 2.4.1 什么是特征预处理

```text
# scikit-learn的解释
provides several common utility functions and transformer classes to change raw feature vectors into a representation that is more suitable for the downstream estimators.
```

翻译过来：通过**一些转换函数**将特征数据**转换成更加适合算法模型**的特征数据过程

可以通过上面那张图来理解

### 1 包含内容

- 数值型数据的无量纲化：
  - 归一化
  - 标准化

### 2 特征预处理API

```python
sklearn.preprocessing
```

#### 为什么我们要进行归一化/标准化？

- 特征的**单位或者大小相差较大，或者某特征的方差相比其他的特征要大出几个数量级**，**容易影响（支配）目标结果**，使得一些算法无法学习到其它的特征

### 约会对象数据

![约会对象数据](<配图/%E7%BA%A6%E4%BC%9A%E5%AF%B9%E8%B1%A1%E6%95%B0%E6%8D%AE.png>)

我们需要用到一些方法进行**无量纲化**，**使不同规格的数据转换到同一规格**

## 2.4.2 归一化

### 1 定义

通过对原始数据进行变换把数据映射到(默认为\[0,1\])之间

### 2 公式

![归一化公式](<配图/%E5%BD%92%E4%B8%80%E5%8C%96%E5%85%AC%E5%BC%8F.png>)

> 作用于每一列，max为一列的最大值，min为一列的最小值,那么X’’为最终结果，mx，mi分别为指定区间值默认mx为1,mi为0

那么怎么理解这个过程呢？我们通过一个例子

![归一化计算过程](<配图/%E5%BD%92%E4%B8%80%E5%8C%96%E8%AE%A1%E7%AE%97%E8%BF%87%E7%A8%8B.png>)

### 3 API

- sklearn.preprocessing.MinMaxScaler (feature\_range=(0,1)… )
  - MinMaxScaler.fit\_transform(X) 
    - X:numpy array格式的数据\[n\_samples,n\_features\]
  - 返回值：转换后的形状相同的array

### 4 数据计算

我们对以下数据进行运算，在data/dating.txt中。保存的就是之前的约会对象数据

```text
milage,Liters,Consumtime,target
40920,8.326976,0.953952,3
14488,7.153469,1.673904,2
26052,1.441871,0.805124,1
75136,13.147394,0.428964,1
38344,1.669788,0.134296,1
```

- 分析

1、实例化MinMaxScaler

2、通过fit\_transform转换

```python
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def minmax_demo():
    """
    归一化演示
    :return: None
    """
    data = pd.read_csv("data/dating.txt")
    print(data)
    # 1、实例化一个转换器类
    transfer = MinMaxScaler(feature_range=(2, 3))
    # 2、调用fit_transform
    data = transfer.fit_transform(data[['milage','Liters','Consumtime']])
    print("最小值最大值归一化处理的结果：\n", data)

    return None
```

返回结果：

```text
     milage     Liters  Consumtime  target
0     40920   8.326976    0.953952       3
1     14488   7.153469    1.673904       2
2     26052   1.441871    0.805124       1
3     75136  13.147394    0.428964       1
..      ...        ...         ...     ...
998   48111   9.134528    0.728045       3
999   43757   7.882601    1.332446       3

[1000 rows x 4 columns]
最小值最大值归一化处理的结果：
 [[ 2.44832535  2.39805139  2.56233353]
 [ 2.15873259  2.34195467  2.98724416]
 [ 2.28542943  2.06892523  2.47449629]
 ..., 
 [ 2.29115949  2.50910294  2.51079493]
 [ 2.52711097  2.43665451  2.4290048 ]
 [ 2.47940793  2.3768091   2.78571804]]
```

在训练集上计算转换参数，测试集沿用同一组参数。下面接着使用 2.1 的 `X_train` 和 `X_test`。

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 问题：如果数据中异常点较多，会有什么影响？

![异常点对归一化影响](<配图/%E5%BC%82%E5%B8%B8%E7%82%B9%E5%AF%B9%E5%BD%92%E4%B8%80%E5%8C%96%E5%BD%B1%E5%93%8D.png>)

### 5 归一化总结

用 `[10, 20, 30]` 归一化时，20 对应 0.5。加入 1000 后，20 对应约 0.01，原来几个数被压到很窄的区间。

## 2.4.3 标准化

### 1 定义

按列减去均值，再除以标准差。对非常量列，拟合所用的数据变换后均值为 0、标准差为 1。

### 2 公式

![标准化公式](<配图/%E6%A0%87%E5%87%86%E5%8C%96%E5%85%AC%E5%BC%8F.png>)

> 作用于每一列，mean为平均值，σ为标准差

所以回到刚才异常点的地方，我们再来看看标准化

![标准化异常点影响](<配图/%E6%A0%87%E5%87%86%E5%8C%96%E5%BC%82%E5%B8%B8%E7%82%B9%E5%BD%B1%E5%93%8D.png>)

- 对于归一化来说：如果出现异常点，影响了最大值和最小值，那么结果显然会发生改变
- 标准化也对极端值敏感。给 `[10, 20, 30]` 加入 1000 后，均值和标准差都会变化，因此原有数值的转换结果也会变化。

### 3 API

- sklearn.preprocessing.StandardScaler( )
  - 处理之后每列来说所有数据都聚集在均值0附近标准差差为1
  - StandardScaler.fit\_transform(X) 
    - X:numpy array格式的数据\[n\_samples,n\_features\]
  - 返回值：转换后的形状相同的array

### 4 数据计算

同样对上面的数据进行处理

- 分析

1、实例化StandardScaler

2、通过fit\_transform转换

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler

def stand_demo():
    """
    标准化演示
    :return: None
    """
    data = pd.read_csv("data/dating.txt")
    print(data)
    # 1、实例化一个转换器类
    transfer = StandardScaler()
    # 2、调用fit_transform
    data = transfer.fit_transform(data[['milage','Liters','Consumtime']])
    print("标准化的结果:\n", data)
    print("每一列特征的平均值：\n", transfer.mean_)
    print("每一列特征的方差：\n", transfer.var_)

    return None
```

返回结果：

```text
     milage     Liters  Consumtime  target
0     40920   8.326976    0.953952       3
1     14488   7.153469    1.673904       2
2     26052   1.441871    0.805124       1
..      ...        ...         ...     ...
997   26575  10.650102    0.866627       3
998   48111   9.134528    0.728045       3
999   43757   7.882601    1.332446       3

[1000 rows x 4 columns]
标准化的结果:
 [[ 0.33193158  0.41660188  0.24523407]
 [-0.87247784  0.13992897  1.69385734]
 [-0.34554872 -1.20667094 -0.05422437]
 ..., 
 [-0.32171752  0.96431572  0.06952649]
 [ 0.65959911  0.60699509 -0.20931587]
 [ 0.46120328  0.31183342  1.00680598]]
每一列特征的平均值：
 [  3.36354210e+04   6.55996083e+00   8.32072997e-01]
每一列特征的方差：
 [  4.81628039e+08   1.79902874e+01   2.46999554e-01]
```

### 5 标准化总结

当后续算法对特征尺度敏感时，可以考虑标准化。若极端值较多，先检查它们的来源，再决定如何缩放。

# 2.5 特征降维

## 学习目标

- 目标
  - 知道特征选择的嵌入式、过滤式以及包裹氏三种方式
  - 应用VarianceThreshold实现删除低方差特征
  - 了解相关系数的特点和计算
  - 应用相关性系数实现特征选择
- 应用
  - 无

## 2.5.1 降维

**降维**是指在某些限定条件下，**降低随机变量(特征)个数**，得到**一组“不相关”主变量**的过程

- 降低随机变量的个数

![降维](<配图/%E9%99%8D%E7%BB%B4.png>)

- 相关特征(correlated feature)
  - 相对湿度与降雨量之间的相关
  - 等等

> 正是因为在进行训练的时候，我们都是使用特征进行学习。如果特征本身存在问题或者特征之间相关性较强，对于算法学习预测会影响较大

## 2.5.2 降维的两种方式

- **特征选择**
- **主成分分析（可以理解一种特征提取的方式）**

## 2.5.3 什么是特征选择

### 1 定义

数据中包含**冗余或无关变量（或称特征、属性、指标等）**，旨在从**原有特征中找出主要特征**。

![鸟类特征选择](<配图/%E9%B8%9F%E7%B1%BB%E7%89%B9%E5%BE%81%E9%80%89%E6%8B%A9.png>)

### 2 方法

- **Filter(过滤式)：主要探究特征本身特点、特征与特征和目标值之间关联**
  - **方差选择法：低方差特征过滤**
  - **相关系数**
- **Embedded (嵌入式)：算法自动选择特征（特征与目标值之间的关联）**
  - **决策树:信息熵、信息增益**
  - **正则化：L1、L2**
  - **深度学习：卷积等**

> 对于Embedded方式，只能在讲解算法的时候在进行介绍，更好的去理解

### 3 模块

```python
sklearn.feature_selection
```

### 4 过滤式

#### 4.1 低方差特征过滤

删除低方差的一些特征，前面讲过方差的意义。再结合方差的大小来考虑这个方式的角度。

- 特征方差小：某个特征大多样本的值比较相近
- 特征方差大：某个特征很多样本的值都有差别

##### 4.1.1 API

- sklearn.feature\_selection.VarianceThreshold(threshold = 0.0) 
  - 删除所有低方差特征
  - VarianceThreshold.fit\_transform(X) 
    - X:numpy array格式的数据\[n\_samples,n\_features\]
    - 返回值：训练集差异低于threshold的特征将被删除。默认值是保留所有非零方差特征，即删除所有样本中具有相同值的特征。

##### 4.1.2 数据计算

先看一个三列小表。阈值设为 0 时，每行都相同的 `constant` 会被删除。

```python
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

X = pd.DataFrame({
    "constant": [1, 1, 1],
    "area": [60, 85, 105],
    "rooms": [2, 3, 3],
})
selector = VarianceThreshold(threshold=0)
print(selector.fit_transform(X))
print(selector.get_feature_names_out().tolist())  # ['area', 'rooms']
```

股票指标的单位和尺度各不相同，直接比较原始方差时要考虑量纲。

我们对**某些股票的指标特征之间进行一个筛选**，数据在"data/factor\_returns.csv"文件当中,除去'index,'date','return'列不考虑**（这些类型不匹配，也不是所需要指标）**

一共这些特征

```
pe_ratio,pb_ratio,market_cap,return_on_asset_net_profit,du_return_on_equity,ev,earnings_per_share,revenue,total_expense
```

```text
index,pe_ratio,pb_ratio,market_cap,return_on_asset_net_profit,du_return_on_equity,ev,earnings_per_share,revenue,total_expense,date,return
0,000001.XSHE,5.9572,1.1818,85252550922.0,0.8008,14.9403,1211444855670.0,2.01,20701401000.0,10882540000.0,2012-01-31,0.027657228229937388
1,000002.XSHE,7.0289,1.588,84113358168.0,1.6463,7.8656,300252061695.0,0.326,29308369223.2,23783476901.2,2012-01-31,0.08235182370820669
2,000008.XSHE,-262.7461,7.0003,517045520.0,-0.5678,-0.5943,770517752.56,-0.006,11679829.03,12030080.04,2012-01-31,0.09978900335112327
3,000060.XSHE,16.476,3.7146,19680455995.0,5.6036,14.617,28009159184.6,0.35,9189386877.65,7935542726.05,2012-01-31,0.12159482758620697
4,000069.XSHE,12.5878,2.5616,41727214853.0,2.8729,10.9097,81247380359.0,0.271,8951453490.28,7091397989.13,2012-01-31,-0.0026808154146886697
```

- 分析

1、初始化VarianceThreshold,指定阀值方差

2、调用fit\_transform

```python
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

def variance_demo():
    """
    删除低方差特征——特征选择
    :return: None
    """
    data = pd.read_csv("data/factor_returns.csv")
    print(data)
    # 1、实例化一个转换器类
    transfer = VarianceThreshold(threshold=1)
    # 2、调用fit_transform
    data = transfer.fit_transform(data.iloc[:, 1:10])
    print("删除低方差特征的结果：\n", data)
    print("形状：\n", data.shape)

    return None
```

返回结果：

```text
            index  pe_ratio  pb_ratio    market_cap  \
0     000001.XSHE    5.9572    1.1818  8.525255e+10   
1     000002.XSHE    7.0289    1.5880  8.411336e+10    
...           ...       ...       ...           ...   
2316  601958.XSHG   52.5408    2.4646  3.287910e+10   
2317  601989.XSHG   14.2203    1.4103  5.911086e+10   

      return_on_asset_net_profit  du_return_on_equity            ev  \
0                         0.8008              14.9403  1.211445e+12   
1                         1.6463               7.8656  3.002521e+11    
...                          ...                  ...           ...   
2316                      2.7444               2.9202  3.883803e+10   
2317                      2.0383               8.6179  2.020661e+11   

      earnings_per_share       revenue  total_expense        date    return  
0                 2.0100  2.070140e+10   1.088254e+10  2012-01-31  0.027657  
1                 0.3260  2.930837e+10   2.378348e+10  2012-01-31  0.082352  
2                -0.0060  1.167983e+07   1.203008e+07  2012-01-31  0.099789   
...                  ...           ...            ...         ...       ...  
2315              0.2200  1.789082e+10   1.749295e+10  2012-11-30  0.137134  
2316              0.1210  6.465392e+09   6.009007e+09  2012-11-30  0.149167  
2317              0.2470  4.509872e+10   4.132842e+10  2012-11-30  0.183629  

[2318 rows x 12 columns]
删除低方差特征的结果：
 [[  5.95720000e+00   1.18180000e+00   8.52525509e+10 ...,   1.21144486e+12
    2.07014010e+10   1.08825400e+10]
 [  7.02890000e+00   1.58800000e+00   8.41133582e+10 ...,   3.00252062e+11
    2.93083692e+10   2.37834769e+10]
 [ -2.62746100e+02   7.00030000e+00   5.17045520e+08 ...,   7.70517753e+08
    1.16798290e+07   1.20300800e+07]
 ..., 
 [  3.95523000e+01   4.00520000e+00   1.70243430e+10 ...,   2.42081699e+10
    1.78908166e+10   1.74929478e+10]
 [  5.25408000e+01   2.46460000e+00   3.28790988e+10 ...,   3.88380258e+10
    6.46539204e+09   6.00900728e+09]
 [  1.42203000e+01   1.41030000e+00   5.91108572e+10 ...,   2.02066110e+11
    4.50987171e+10   4.13284212e+10]]
形状：
 (2318, 8)
```

#### 4.2 相关系数

- 皮尔逊相关系数(Pearson Correlation Coefficient)
  - 反映变量之间相关关系密切程度的统计指标

##### 4.2.2 公式计算案例(了解，不用记忆)

- 公式

![相关系数公式](<配图/%E7%9B%B8%E5%85%B3%E7%B3%BB%E6%95%B0%E5%85%AC%E5%BC%8F.png>)

- 比如说我们计算年广告费投入与月均销售额

![广告费表](<配图/%E5%B9%BF%E5%91%8A%E8%B4%B9%E8%A1%A8.png>)

那么之间的相关系数怎么计算

![广告费统计系数结果](<配图/%E5%B9%BF%E5%91%8A%E8%B4%B9%E7%BB%9F%E8%AE%A1%E7%B3%BB%E6%95%B0%E7%BB%93%E6%9E%9C.png>)

最终计算：

![相关系数计算数字结果](<配图/%E7%9B%B8%E5%85%B3%E7%B3%BB%E6%95%B0%E8%AE%A1%E7%AE%97%E6%95%B0%E5%AD%97%E7%BB%93%E6%9E%9C.png>)

= 0.9942

**所以我们最终得出结论是广告投入费与月平均销售额之间有高度的正相关关系。**

这个结果说明广告费和销量在这批数据里同向变化。判断广告是否导致销量增加，还需要其他证据。

##### 4.2.3 特点

**相关系数的值介于–1与+1之间，即–1≤ r ≤+1**。其性质如下：

- **当r\>0时，表示两变量正相关，r\<0时，两变量为负相关**
- 当\|r\|=1时，表示两变量为完全相关，当 r=0 时，表示两变量没有线性相关
- **当0\<\|r\|\<1时，表示两变量存在一定程度的相关。且\|r\|越接近1，两变量间线性关系越密切；\|r\|越接近于0，表示两变量的线性相关越弱**

> 这个符号：\|r\|为r的绝对值， \|-5\| = 5

##### 4.2.4 API

- from scipy.stats import pearsonr
  - x : (N,) array\_like
  - y : (N,) array\_like Returns: (Pearson’s correlation coefficient, p-value)

##### 4.2.5 案例：股票的财务指标相关性计算

我们刚才的股票的这些指标进行相关性计算， 假设我们以

```python
factor = ['pe_ratio','pb_ratio','market_cap','return_on_asset_net_profit','du_return_on_equity','ev','earnings_per_share','revenue','total_expense']
```

这些特征当中的两两进行计算，得出相关性高的一些特征

![指标相关性结果](<配图/%E6%8C%87%E6%A0%87%E7%9B%B8%E5%85%B3%E6%80%A7%E7%BB%93%E6%9E%9C.png>)

- 分析
  - 两两特征之间进行相关性计算

```python
import pandas as pd
from scipy.stats import pearsonr

def pearsonr_demo():
    """
    相关系数计算
    :return: None
    """
    data = pd.read_csv("data/factor_returns.csv")

    factor = ['pe_ratio', 'pb_ratio', 'market_cap', 'return_on_asset_net_profit', 'du_return_on_equity', 'ev',
              'earnings_per_share', 'revenue', 'total_expense']

    for i in range(len(factor)):
        for j in range(i, len(factor) - 1):
            print(
                "指标%s与指标%s之间的相关性大小为%f" % (factor[i], factor[j + 1], pearsonr(data[factor[i]], data[factor[j + 1]])[0]))

    return None
```

返回结果：

```text
指标pe_ratio与指标pb_ratio之间的相关性大小为-0.004389
指标pe_ratio与指标market_cap之间的相关性大小为-0.068861
指标pe_ratio与指标return_on_asset_net_profit之间的相关性大小为-0.066009
指标pe_ratio与指标du_return_on_equity之间的相关性大小为-0.082364
指标pe_ratio与指标ev之间的相关性大小为-0.046159
指标pe_ratio与指标earnings_per_share之间的相关性大小为-0.072082
指标pe_ratio与指标revenue之间的相关性大小为-0.058693
指标pe_ratio与指标total_expense之间的相关性大小为-0.055551
指标pb_ratio与指标market_cap之间的相关性大小为0.009336
指标pb_ratio与指标return_on_asset_net_profit之间的相关性大小为0.445381
指标pb_ratio与指标du_return_on_equity之间的相关性大小为0.291367
指标pb_ratio与指标ev之间的相关性大小为-0.183232
指标pb_ratio与指标earnings_per_share之间的相关性大小为0.198708
指标pb_ratio与指标revenue之间的相关性大小为-0.177671
指标pb_ratio与指标total_expense之间的相关性大小为-0.173339
指标market_cap与指标return_on_asset_net_profit之间的相关性大小为0.214774
指标market_cap与指标du_return_on_equity之间的相关性大小为0.316288
指标market_cap与指标ev之间的相关性大小为0.565533
指标market_cap与指标earnings_per_share之间的相关性大小为0.524179
指标market_cap与指标revenue之间的相关性大小为0.440653
指标market_cap与指标total_expense之间的相关性大小为0.386550
指标return_on_asset_net_profit与指标du_return_on_equity之间的相关性大小为0.818697
指标return_on_asset_net_profit与指标ev之间的相关性大小为-0.101225
指标return_on_asset_net_profit与指标earnings_per_share之间的相关性大小为0.635933
指标return_on_asset_net_profit与指标revenue之间的相关性大小为0.038582
指标return_on_asset_net_profit与指标total_expense之间的相关性大小为0.027014
指标du_return_on_equity与指标ev之间的相关性大小为0.118807
指标du_return_on_equity与指标earnings_per_share之间的相关性大小为0.651996
指标du_return_on_equity与指标revenue之间的相关性大小为0.163214
指标du_return_on_equity与指标total_expense之间的相关性大小为0.135412
指标ev与指标earnings_per_share之间的相关性大小为0.196033
指标ev与指标revenue之间的相关性大小为0.224363
指标ev与指标total_expense之间的相关性大小为0.149857
指标earnings_per_share与指标revenue之间的相关性大小为0.141473
指标earnings_per_share与指标total_expense之间的相关性大小为0.105022
指标revenue与指标total_expense之间的相关性大小为0.995845
```

从中我们得出

- 指标revenue与指标total\_expense之间的相关性大小为0.995845
- 指标return\_on\_asset\_net\_profit与指标du\_return\_on\_equity之间的相关性大小为0.818697

我们也可以通过画图来观察结果

```python
import matplotlib.pyplot as plt
plt.figure(figsize=(20, 8), dpi=100)
plt.scatter(data['revenue'], data['total_expense'])
plt.show()
```

![](<配图/%E7%9B%B8%E5%85%B3%E7%B3%BB%E6%95%B0.png>)

这些高度相关的指标可以作为后续筛选的候选。是否保留、删除或组合，需要结合业务含义和模型评估。

# 2.6 主成分分析

## 学习目标

- 目标
  - 应用PCA实现特征的降维
- 应用
  - 用户与物品类别之间主成分分析

## 2.6.1 什么是主成分分析(PCA)

- 定义：PCA 把原特征组合成新的特征，称为主成分。保留较少的主成分，就能用更少的列表示数据。
- 作用：**是数据维数压缩，尽可能降低原数据的维数（复杂度），损失少量信息。**
- 应用：回归分析或者聚类分析当中

> 对于信息一词，在决策树中会进行介绍

那么更好的理解这个过程呢？我们来看一张图

![PCA解释图](<配图/PCA%E8%A7%A3%E9%87%8A%E5%9B%BE.png>)

### 1 计算案例理解(了解，无需记忆)

假设对于给定5个点，数据如下

```
(-1,-2)
(-1, 0)
( 0, 0)
( 2, 1)
( 0, 1)
```

![PCA计算图](<配图/PCA%E8%AE%A1%E7%AE%97%E5%9B%BE.png>)

要求：将这个二维的数据简化成一维？ 并且损失少量的信息

![PCA坐标轴结果](<配图/PCA%E5%9D%90%E6%A0%87%E8%BD%B4%E7%BB%93%E6%9E%9C.png>)

把每个点投影到一条直线上，记下它沿直线的坐标，就能用一个数表示这个点。第一主成分选择投影后方差最大的方向。下面的矩阵运算可选读。

![PCA运算过程](<配图/PCA%E8%BF%90%E7%AE%97%E8%BF%87%E7%A8%8B.png>)

### 2 API

- sklearn.decomposition.PCA(n\_components=None)
  - 将数据分解为较低维数空间
  - n\_components:
    - **0 到 1 之间的小数：在本课使用的完整求解方式下，指定累计解释方差比例的目标**
    - **整数：指定主成分数，例如 2 表示输出两列**
  - PCA.fit\_transform(X) X:numpy array格式的数据\[n\_samples,n\_features\]
  - 返回值：转换后指定维度的array

### 3 数据计算

先拿个简单的数据计算一下

```python
[[2,8,4,5],
[6,3,0,8],
[5,4,9,1]]
```

```python
from sklearn.decomposition import PCA

def pca_demo():
    """
    对数据进行PCA降维
    :return: None
    """
    data = [[2,8,4,5], [6,3,0,8], [5,4,9,1]]

    # 1、实例化PCA, 小数——累计解释方差比例的目标
    transfer = PCA(n_components=0.9, svd_solver="full")
    # 2、调用fit_transform
    data1 = transfer.fit_transform(data)

    print("以90%累计解释方差为目标，降维结果为：\n", data1)

    # 1、实例化PCA, 整数——指定降维到的维数
    transfer2 = PCA(n_components=3)
    # 2、调用fit_transform
    data2 = transfer2.fit_transform(data)
    print("降维到3维的结果：\n", data2)

    return None
```

返回结果：

```text
以90%累计解释方差为目标，降维结果为：
 [[ -3.13587302e-16   3.82970843e+00]
 [ -5.74456265e+00  -1.91485422e+00]
 [  5.74456265e+00  -1.91485422e+00]]
降维到3维的结果：
 [[ -3.13587302e-16   3.82970843e+00   4.59544715e-16]
 [ -5.74456265e+00  -1.91485422e+00   4.59544715e-16]
 [  5.74456265e+00  -1.91485422e+00   4.59544715e-16]]
```

## 2.6.2 案例：探究用户对物品类别的喜好细分降维

![instacart](<配图/instacart.png>)

数据如下：

- order\_products\_\_prior.csv：订单与商品信息

  
  - 字段：**order\_id**, **product\_id**, add\_to\_cart\_order, reordered
- products.csv：商品信息

  
  - 字段：**product\_id**, product\_name, **aisle\_id**, department\_id
- orders.csv：用户的订单信息 
  - 字段：**order\_id**,**user\_id**,eval\_set,order\_number,….
- aisles.csv：商品所属具体物品类别
  - 字段： **aisle\_id**, **aisle**

### 1 需求

![instacart效果](<配图/instacart%E6%95%88%E6%9E%9C.png>)

![instacartPCA结果](<配图/instacartPCA%E7%BB%93%E6%9E%9C.png>)

### 2 分析

- 合并表，使得**user\_id**与**aisle**在一张表当中
- 进行交叉表变换
- 进行降维

先练习一张小交叉表。每行是一位用户，每列是一个商品品类，表中是购买次数。

```python
import pandas as pd
from sklearn.decomposition import PCA

table = pd.DataFrame({
    "水果": [4, 1, 3],
    "面包": [1, 4, 2],
    "牛奶": [3, 0, 2],
    "零食": [0, 3, 1],
}, index=["A", "B", "C"])
reduced = PCA(n_components=2).fit_transform(table)
print(table.shape, reduced.shape)  # (3, 4) (3, 2)
```

上面的小案例可以直接运行。下面的完整案例使用原资料中的 `instacart` 数据目录，运行前请把该目录复制到 `data/` 下。

### 3 完整代码

```python
import pandas as pd
from sklearn.decomposition import PCA

# 1、获取数据集
# ·商品信息- products.csv：
# Fields：product_id, product_name, aisle_id, department_id
# ·订单与商品信息- order_products__prior.csv：
# Fields：order_id, product_id, add_to_cart_order, reordered 
# ·用户的订单信息- orders.csv：
# Fields：order_id, user_id,eval_set, order_number,order_dow, order_hour_of_day, days_since_prior_order 
# ·商品所属具体物品类别- aisles.csv：
# Fields：aisle_id, aisle     
products = pd.read_csv("data/instacart/products.csv")
order_products = pd.read_csv("data/instacart/order_products__prior.csv")
orders = pd.read_csv("data/instacart/orders.csv")
aisles = pd.read_csv("data/instacart/aisles.csv")

# 2、合并表，将user_id和aisle放在一张表上
# 1）合并orders和order_products on=order_id tab1:order_id, product_id, user_id
tab1 = pd.merge(orders, order_products, on="order_id")
# 2）合并tab1和products on=product_id tab2:aisle_id
tab2 = pd.merge(tab1, products, on="product_id")
# 3）合并tab2和aisles on=aisle_id tab3:user_id, aisle
tab3 = pd.merge(tab2, aisles, on="aisle_id")

# 3、交叉表处理，把user_id和aisle进行分组
table = pd.crosstab(tab3["user_id"], tab3["aisle"])
print("降维前：", table.shape)

# 4、主成分分析的方法进行降维
# 1）实例化一个转换器类PCA
transfer = PCA(n_components=0.95, svd_solver="full")
# 2）fit_transform
data = transfer.fit_transform(table)

print("降维后：", data.shape)
```

返回结果：

```python
(206209, 44)
```

# 总结

![](<配图/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0day01.png>)

- 文本和类别需要数值表示时，考虑特征提取。
- 数值列尺度相差大，且模型对尺度敏感时，考虑缩放。
- 想保留部分原列时，考虑特征选择。可以用较少的新列表示数据时，考虑 PCA。

# 每日作业

1. 在房屋数据表中找出一个样本、两个特征和一个目标。
2. 判断预测气温、预测天气类别、自动给顾客分组分别属于哪类任务。
3. 标准化怎样处理一列数值？加入一个极端值后，转换结果会怎样变化？
4. 下面哪一行需要改？为什么？

```python
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)
```

**参考答案**

1. 一套房屋是一个样本，面积和房间数是特征，成交价是目标。
2. 依次是回归、分类和聚类。
3. 先减均值，再除以标准差。极端值会改变均值和标准差，进而改变转换结果。
4. 第二行改为 `scaler.transform(X_test)`。测试集沿用训练集算出的参数。
