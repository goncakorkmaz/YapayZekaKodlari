import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.datasets import load_iris

# 1. iris veri setini yükle
iris = load_iris()

#2. dataframe oluştur 
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names

)

# 3. tür isimlerini ekle
df["species"] =pd.Categorical.from_codes(
    iris.target,
    iris.target_names

)

# 4. ilk 5 satırı görüntüle 
print("ilk 5 satır:")
print(df.head())

# 5. veri seti bilgileri
print("\nVeri seti bilgileri:")
print(df.info())

# 6. istatistiksel analiz 
print("\nistattistiksel bilgiler:")
print(df.info())

# 7. eksik veri kontrolü 
print("\neksik veriler:")
print(df.isnull().sum())

# 8. türlerin sayısını göster
print("\ntür dağılımı:")
print(df["species"].value_counts())
