
## 欺诈行为检测
本案例主要是分析金融交易中如何预测交易双方的欺诈行为

本案例及其数据集来源链接:https://www.kaggle.com/ntnu-testimon/paysim1/data

案例使用的数据描述如下

step 小时

type 转账类型, 包含CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER

amount 转账金额

nameOrig 转账付款人

oldbalanceOrg 付款人交易前账户余额

newbalanceOrig 付款人交易后账户余额

nameDest 转账收款人

oldbalanceDest 收款人交易前账户余额

newbalanceDest 收款人交易后账户余额

isFraud 是欺诈行为(1), 不是欺诈行为(0)

isFlaggedFraud 交易金额是否超过20万货币单位, 是为1, 否为0

### 以下为分析过程
1. 导入数据集
2. 清洗/初步处理数据
3. 查看/筛选高价值数据
4. 建立和调整数学模型
5. 评估模型, 预测结果


```python
#导入相关工具库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline

from sklearn import preprocessing
from scipy.stats import skew, boxcox
import zipfile
import os
```


```python
#读取数据集准备
dataset_path = './'
csvfile_path=os.path.join(dataset_path, 'PS_20174392719_1491204439457_log.csv')

#读取数据集
raw_data = pd.read_csv(csvfile_path)
#查看数据集
#数据预览
print(raw_data.head())
print('\n')
#数据统计信息
print(raw_data.describe())
print('\n')
#数据集基本信息
print(raw_data.info())
```

       step      type    amount     nameOrig  oldbalanceOrg  newbalanceOrig  \
    0     1   PAYMENT   9839.64  C1231006815       170136.0       160296.36   
    1     1   PAYMENT   1864.28  C1666544295        21249.0        19384.72   
    2     1  TRANSFER    181.00  C1305486145          181.0            0.00   
    3     1  CASH_OUT    181.00   C840083671          181.0            0.00   
    4     1   PAYMENT  11668.14  C2048537720        41554.0        29885.86   
    
          nameDest  oldbalanceDest  newbalanceDest  isFraud  isFlaggedFraud  
    0  M1979787155             0.0             0.0        0               0  
    1  M2044282225             0.0             0.0        0               0  
    2   C553264065             0.0             0.0        1               0  
    3    C38997010         21182.0             0.0        1               0  
    4  M1230701703             0.0             0.0        0               0  
    
    
                   step        amount  oldbalanceOrg  newbalanceOrig  \
    count  6.362620e+06  6.362620e+06   6.362620e+06    6.362620e+06   
    mean   2.433972e+02  1.798619e+05   8.338831e+05    8.551137e+05   
    std    1.423320e+02  6.038582e+05   2.888243e+06    2.924049e+06   
    min    1.000000e+00  0.000000e+00   0.000000e+00    0.000000e+00   
    25%    1.560000e+02  1.338957e+04   0.000000e+00    0.000000e+00   
    50%    2.390000e+02  7.487194e+04   1.420800e+04    0.000000e+00   
    75%    3.350000e+02  2.087215e+05   1.073152e+05    1.442584e+05   
    max    7.430000e+02  9.244552e+07   5.958504e+07    4.958504e+07   
    
           oldbalanceDest  newbalanceDest       isFraud  isFlaggedFraud  
    count    6.362620e+06    6.362620e+06  6.362620e+06    6.362620e+06  
    mean     1.100702e+06    1.224996e+06  1.290820e-03    2.514687e-06  
    std      3.399180e+06    3.674129e+06  3.590480e-02    1.585775e-03  
    min      0.000000e+00    0.000000e+00  0.000000e+00    0.000000e+00  
    25%      0.000000e+00    0.000000e+00  0.000000e+00    0.000000e+00  
    50%      1.327057e+05    2.146614e+05  0.000000e+00    0.000000e+00  
    75%      9.430367e+05    1.111909e+06  0.000000e+00    0.000000e+00  
    max      3.560159e+08    3.561793e+08  1.000000e+00    1.000000e+00  
    
    
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 6362620 entries, 0 to 6362619
    Data columns (total 11 columns):
    step              int64
    type              object
    amount            float64
    nameOrig          object
    oldbalanceOrg     float64
    newbalanceOrig    float64
    nameDest          object
    oldbalanceDest    float64
    newbalanceDest    float64
    isFraud           int64
    isFlaggedFraud    int64
    dtypes: float64(5), int64(3), object(3)
    memory usage: 534.0+ MB
    None



```python
#查看转账类型
print(raw_data['type'].value_counts())

fig, ax=plt.subplots(1,1,figsize=(8,4))
raw_data['type'].value_counts().plot(kind='bar', title='Transaction Type', ax=ax, figsize=(8,4))
plt.show()
```

    CASH_OUT    2237500
    PAYMENT     2151495
    CASH_IN     1399284
    TRANSFER     532909
    DEBIT         41432
    Name: type, dtype: int64



![png](output_5_1.png)



```python
#查看转账类型和欺诈标记的记录
ax = raw_data.groupby(['type', 'isFraud']).size().plot(kind='bar')
ax.set_title(' of transactions vs(type + isFraud)')
ax.set_xlabel('(type, isFraud)')
ax.set_ylabel(' of transaction')

#添加标注
for p in ax.patches:
    ax.annotate(str(format(int(p.get_height()),',d')),(p.get_x(),p.get_height()*1.01))
```


![png](output_6_0.png)


#### 由上图可以得知, 存在欺诈行为的转账类型为transfer和cash_out两种类型, 后面将单独分析这两种转账类型与欺诈行为之间的关系.


```python
#查看转账类型和商业模型标记的欺诈记录
ax=raw_data.groupby(['type', 'isFlaggedFraud']).size().plot(kind='bar')
ax.set_title('of transactions vs (type + isFlaggedFraud)')
ax.set_xlabel('(type, isFlaggedFraud)')
ax.set_ylabel(' of transaction')

#添加标注
for p in ax.patches:
    ax.annotate(str(format(int(p.get_height()),',d')),(p.get_x(),p.get_height()*1.01))
```


![png](output_8_0.png)



```python
#重点分析transfer转账类型, 因为其中有欺诈行为, 但商业模型标记的数量占比较低
fig,axs=plt.subplots(2,2,figsize=(10,10))
transfer_data=raw_data[raw_data['type']=='TRANSFER']

a=sns.boxplot(x='isFlaggedFraud',y='amount',data=transfer_data,ax=axs[0][0])
axs[0][0].set_yscale('log')

b=sns.boxplot(x='isFlaggedFraud',y='oldbalanceDest',data=transfer_data,ax=axs[0][1])
axs[0][1].set(ylim=(0,0.5e8))

c=sns.boxplot(x='isFlaggedFraud',y='oldbalanceOrg',data=transfer_data,ax=axs[1][0])
axs[1][0].set(ylim=(0,3e7))

d=sns.regplot(x='oldbalanceOrg',y='amount',data=transfer_data[transfer_data['isFlaggedFraud']==1],ax=axs[1][1])
plt.show()
```


![png](output_9_0.png)



```python
transfer_data.head()
```




<div>
<style>
    .dataframe thead tr:only-child th {
        text-align: right;
    }

    .dataframe thead th {
        text-align: left;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>step</th>
      <th>type</th>
      <th>amount</th>
      <th>nameOrig</th>
      <th>oldbalanceOrg</th>
      <th>newbalanceOrig</th>
      <th>nameDest</th>
      <th>oldbalanceDest</th>
      <th>newbalanceDest</th>
      <th>isFraud</th>
      <th>isFlaggedFraud</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>1</td>
      <td>TRANSFER</td>
      <td>181.00</td>
      <td>C1305486145</td>
      <td>181.00</td>
      <td>0.0</td>
      <td>C553264065</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>19</th>
      <td>1</td>
      <td>TRANSFER</td>
      <td>215310.30</td>
      <td>C1670993182</td>
      <td>705.00</td>
      <td>0.0</td>
      <td>C1100439041</td>
      <td>22425.00</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>24</th>
      <td>1</td>
      <td>TRANSFER</td>
      <td>311685.89</td>
      <td>C1984094095</td>
      <td>10835.00</td>
      <td>0.0</td>
      <td>C932583850</td>
      <td>6267.00</td>
      <td>2719172.89</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>58</th>
      <td>1</td>
      <td>TRANSFER</td>
      <td>62610.80</td>
      <td>C1976401987</td>
      <td>79114.00</td>
      <td>16503.2</td>
      <td>C1937962514</td>
      <td>517.00</td>
      <td>8383.29</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>78</th>
      <td>1</td>
      <td>TRANSFER</td>
      <td>42712.39</td>
      <td>C283039401</td>
      <td>10363.39</td>
      <td>0.0</td>
      <td>C1330106945</td>
      <td>57901.66</td>
      <td>24044.18</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
 #处理存在欺诈记录的转账类型的数据
used_data=raw_data[(raw_data['type']=='TRANSFER')|(raw_data['type']=='CASH_OUT')]
#删除暂时不同的数据列
used_data.drop(['step','nameOrig','nameDest','isFlaggedFraud'],axis=1,inplace=True)
#重新设置索引
used_data=used_data.reset_index(drop=True)

#将type转换成Boolean类型数据
type_label_encoder=preprocessing.LabelEncoder()
type_category=type_label_encoder.fit_transform(used_data['type'].values)
used_data['typeCategory']=type_category

print(used_data.head())
```

    /Users/dongxiaow/.virtualenvs/mach/lib/python3.6/site-packages/ipykernel_launcher.py:4: SettingWithCopyWarning: 
    A value is trying to be set on a copy of a slice from a DataFrame
    
    See the caveats in the documentation: http://pandas.pydata.org/pandas-docs/stable/indexing.html#indexing-view-versus-copy
      after removing the cwd from sys.path.


           type     amount  oldbalanceOrg  newbalanceOrig  oldbalanceDest  \
    0  TRANSFER     181.00          181.0             0.0             0.0   
    1  CASH_OUT     181.00          181.0             0.0         21182.0   
    2  CASH_OUT  229133.94        15325.0             0.0          5083.0   
    3  TRANSFER  215310.30          705.0             0.0         22425.0   
    4  TRANSFER  311685.89        10835.0             0.0          6267.0   
    
       newbalanceDest  isFraud  typeCategory  
    0            0.00        1             1  
    1            0.00        1             0  
    2        51513.44        0             0  
    3            0.00        0             1  
    4      2719172.89        0             1  



```python
#查看变量间的相关性
sns.heatmap(used_data.corr())
```




    <matplotlib.axes._subplots.AxesSubplot at 0x121eacc88>




![png](output_12_1.png)



```python
#查看转账类型记录个数
ax=used_data['type'].value_counts().plot(kind='bar',title='Transaction Type',figsize=(6,6))
for p in ax.patches:
    ax.annotate(str(format(int(p.get_height()),',d')),(p.get_x(),p.get_height()*1.01))
plt.show()

#查看转账类型中欺诈记录个数
ax=pd.value_counts(used_data['isFraud'],sort=True).sort_index().plot(kind='bar',title='Fraud Transaction Count')
for p in ax.patches:
    ax.annotate(str(format(int(p.get_height()),',d')),(p.get_x(),p.get_height()))
plt.show()
```


![png](output_13_0.png)



![png](output_13_1.png)



```python
#建立模型进行预测
#准备数据
feature_names=['amount','oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest','typeCategory']
x=used_data[feature_names]
y=used_data['isFraud']
print(x.head())
print(y.head())
```

          amount  oldbalanceOrg  newbalanceOrig  oldbalanceDest  newbalanceDest  \
    0     181.00          181.0             0.0             0.0            0.00   
    1     181.00          181.0             0.0         21182.0            0.00   
    2  229133.94        15325.0             0.0          5083.0        51513.44   
    3  215310.30          705.0             0.0         22425.0            0.00   
    4  311685.89        10835.0             0.0          6267.0      2719172.89   
    
       typeCategory  
    0             1  
    1             0  
    2             0  
    3             1  
    4             1  
    0    1
    1    1
    2    0
    3    0
    4    0
    Name: isFraud, dtype: int64



```python
#处理不平衡数据
#欺诈记录的条数
number_records_fraud=len(used_data[used_data['isFraud']==1])
#欺诈记录的索引
fraud_indices=used_data[used_data['isFraud']==1].index.values

#得到非欺诈记录的索引
nonfraud_indices=used_data[used_data['isFraud']==0].index

#随机选取相同数量的非欺诈记录
random_nonfraud_indices=np.random.choice(nonfraud_indices,number_records_fraud,replace=False)
random_nonfraud_indices=np.array(random_nonfraud_indices)

#整合两类样本的索引
under_sample_indices=np.concatenate([fraud_indices,random_nonfraud_indices])
under_sample_data=used_data.iloc[under_sample_indices,:]


x_undersample=under_sample_data[feature_names].values
y_undersample=under_sample_data['isFraud'].values

#显示样本比例
print('非欺诈记录比例:', len(under_sample_data[under_sample_data['isFraud']==0])/len(under_sample_data))
print('欺诈记录比例:',len(under_sample_data[under_sample_data['isFraud']==1])/len(under_sample_data))
print('欠采样记录数:',len(under_sample_data))
```

    非欺诈记录比例: 0.5
    欺诈记录比例: 0.5
    欠采样记录数: 16426



```python
#采用逻辑回归模型进行预测
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,auc

#分割训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(x_undersample, y_undersample, test_size=0.3,random_state=0)

lr_model = LogisticRegression()
lr_model.fit(x_train, y_train)

y_pred_score = lr_model.decision_function(x_test)

fpr,tpr,thresholds = roc_curve(y_test,y_pred_score)
roc_auc=auc(fpr,tpr)

#Plot, ROC
plt.title('Receiver Operating Characteristic')
plt.plot(fpr, tpr, 'b', label='AUC = %0.2f'% roc_auc)
plt.legend(loc='lower right')
plt.plot([0,1],[0,1],'r--')
plt.xlim([-0.1,1.0])
plt.ylim([-0.1,1.01])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show()
```


![png](output_16_0.png)



```python
print(lr_model)
print(lr_model.intercept_ )
print(lr_model.coef_)
print(x.columns.tolist())
```

    LogisticRegression(C=1.0, class_weight=None, dual=False, fit_intercept=True,
              intercept_scaling=1, max_iter=100, multi_class='ovr', n_jobs=1,
              penalty='l2', random_state=None, solver='liblinear', tol=0.0001,
              verbose=0, warm_start=False)
    [-1.21273105e-09]
    [[-1.16695120e-06  2.39179121e-05 -2.33567264e-05  1.37031313e-05
      -1.39690973e-05  4.77284963e-10]]
    ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'typeCategory']



```python

```
