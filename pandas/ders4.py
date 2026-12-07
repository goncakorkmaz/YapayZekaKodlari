# sayisal diziler oluşturmak ve matematiksel işlemler 
import numpy as np

# pandas kütüphanesini içe aktar 
# verileri tablo şeklinde düzenlemek ve Excel dosyalar 
import pandas as pd

# satırlar ayları,sütunlar ise harcama kalemlerini temsil eder
# harcamalar türk lirası (TL) cinsindendir.
veriler = np.array([[6500, 1800, 3200], #ekim ayı harcamları
                    [6200, 1750,2900],  #kasım ayı harcamaları
                    [6900,1900,3400]])  # aralık ayı harcamaları

# NumPy dizisini pandas DataFrame tablosuna dönüştür.
# columns parametresi sütun adlarını belirler.
# index parametresi satır adlarını (ayları) belirler.

tablo= pd.DataFrame( veriler,
                    columns = ["market", "ulaşım", "faturalar"],
                    index = ["ekim","kasım","aralık"])

# DataFrame tablosunu Excel dosyasına kaydet.
# Dosya adi : harcamalar.xlsx
# sheet_name : Excel sayfasının adı. 
# # index = True olduğu için ay adları da Excel'e yazılır.
# # Excel yazma işlemi için openpyxl kütüphanesi gerekir.

tablo.to_excel( "harcamalar.xlsx", sheet_name="harcamalar") 




okunan = pd.read_excel("harcamalar.xlsx", index_col=0)




dizi = okunan.to_numpy()




print("excel ' den okunan tablo:")
print(okunan)



print("numpy dizisi:")
print(dizi)




print("\nAylık toplamlar (TL) :", dizi.sum(axis =1)) 


print(
"kalem ortalamaları (TL):",
dizi.mean(axis=0).round(1)
)