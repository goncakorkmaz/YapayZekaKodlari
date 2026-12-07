# İris veri seti
import pandas as pd
from sklearn.datasets import load_iris

# veri setini yükle
iris = load_iris()

#DataFrame oluştur
df = pd.DataFrame(iris.data, columns=iris.feature_names)

#ilk 5 satırı göster
print(df.head())

print(df.head(10))

##

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.datasets import load_iris

# 1. iris veri setini yükle
iris = load_iris()