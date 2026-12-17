import numpy
import numpy as np
import matplotlib
import pandas as pd
import csv
import datetime
from optparse import OptionParser
from pandas.core.frame import DataFrame
import os
import numpy as np
import pandas as pd
from numpy import random
path = os.path.dirname(os.path.dirname(__file__))
USAGE = 'Usage: %prog [options] '
parser = OptionParser(USAGE, version='%prog 1.3')

parser.add_option('-t', '--train_data',default='',dest="tra_dat",type="string",
				  help='Input training data [required]')
opt, args = parser.parse_args()
train = opt.tra_dat
xx = pd.read_csv(train,header=None)
xx = pd.DataFrame(xx)
tmp = xx.iloc[:,5]
t = xx.shape[0]
arr1 = random.random(size=(t,3))
arr1 = pd.DataFrame(arr1)
fnn = [242,243,248]
for j in range(0, 3):
    z = []
    z = pd.DataFrame(z)
    xx = pd.read_csv(train,header=None)
    xx = pd.DataFrame(xx)
    yy = []
    for i in range(xx.shape[0]):
        x = xx.iloc[i, :]
        x = pd.DataFrame(x)
        x = x.T
        k = fnn[j]
        k = str(k)
        qq = k
        qq = str(qq)
        data1 = pd.read_csv(path + '/predict/' + qq + '.fnn/testR1/1.FNN/Model_1/trained.fc1.weight.bias.txt', header=0,sep='\t')
        df1 = pd.DataFrame(data1)
        aa = df1.iloc[:,7]
        df1.drop(df1.columns[0],axis=1,inplace=True)
        df1.drop(df1.columns[6],axis=1,inplace=True)
        a = df1.T
        y = np.dot(x,a)
        y = pd.DataFrame(y)
        aa = pd.DataFrame(aa)
        for i in range(a.shape[1]):
            y.iloc[0,i] = y.iloc[0,i] + aa.iloc[i,0]
            y.iloc[0,i] = max(0,y.iloc[0,i])
        y = pd.DataFrame(y)

        data2 = pd.read_csv(path + '/predict/' + qq + '.fnn/testR1/1.FNN/Model_1/trained.fc2.weight.bias.txt', header=0,sep='\t')
        df2 = pd.DataFrame(data2)
        bb = df2.iloc[:,21]
        df2.drop(df2.columns[0],axis=1,inplace=True)
        df2.drop(df2.columns[20],axis=1,inplace=True)
        b = df2.T
        y1 = np.dot(y,b)
        y1 = pd.DataFrame(y1)
        bb = pd.DataFrame(bb)
        for i in range(b.shape[1]):
            y1.iloc[0,i] = y1.iloc[0,i] + bb.iloc[i,0]
            y1.iloc[0, i] = max(0, y1.iloc[0, i])
        y1 = pd.DataFrame(y1)

        data3 = pd.read_csv(path + '/predict/' + qq + '.fnn/testR1/1.FNN/Model_1/trained.fc3.weight.bias.txt', header=0,sep='\t')
        df3 = pd.DataFrame(data3)
        cc = df3.iloc[:,21]
        df3.drop(df3.columns[0],axis=1,inplace=True)
        df3.drop(df3.columns[20],axis=1,inplace=True)
        c = df3.T
        y2 = np.dot(y1,c)
        y2 = pd.DataFrame(y2)
        cc = pd.DataFrame(cc)
        for i in range(c.shape[1]):
            y2.iloc[0,i] = y2.iloc[0,i] + cc.iloc[i,0]
            y2.iloc[0, i] = max(0, y2.iloc[0, i])
        y2 = pd.DataFrame(y2)

        data4 = pd.read_csv(path + '/predict/' + qq + '.fnn/testR1/1.FNN/Model_1/trained.fc4.weight.bias.txt', header=0,sep='\t')
        df4 = pd.DataFrame(data4)
        dd = df4.iloc[:,21]
        df4.drop(df4.columns[0],axis=1,inplace=True)
        df4.drop(df4.columns[20],axis=1,inplace=True)
        d = df4.T
        y3 = np.dot(y2,d)
        y3 = pd.DataFrame(y3)
        dd = pd.DataFrame(dd)
        for i in range(d.shape[1]):
            y3.iloc[0,i] = y3.iloc[0,i] + dd.iloc[i,0]
        y3 = pd.DataFrame(y3)
        yy.append(y3.values.flatten())
    yy = pd.DataFrame(yy)
    arr1.iloc[:, j] = yy.iloc[:, 0]

arr2 = random.random(size=(t,1))
arr2 = pd.DataFrame(arr2)
for i in range(len(arr2)):
    arr2.iloc[i,0] = (arr1.iloc[i,0] + arr1.iloc[i,1] + arr1.iloc[i,2])/3

f = []
ff = []
t = pd.concat([tmp,arr2],axis=1)
t.columns = ['Temp','Fit']

c5_folder = os.path.join(path, "")
if not os.path.exists(c5_folder):
    os.makedirs(c5_folder)

txt_filename = ""
txt_save_path = os.path.join(c5_folder, txt_filename)

t.to_csv(txt_save_path, sep='\t', encoding='utf-8', index=None, header=True)
print(f"Saved to: {txt_save_path}")