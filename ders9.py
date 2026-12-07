# KNN ile meyve sınıflandırma

from sklearn.neighbors import KNeighborsClassifier

# Eğitim verileri: ağırlık (gram), Çap(cm)
X=[
    [150,7],
    [160,8],
    [140,7],
    [200,9],
    [210,10],
    [190,9]

]

#meyve sınıfları
y = [
    "elma",
    "elma",
    "elma",
    "portakal",
    "portakal",
    "portakal"

]

#KNN modelini oluştur (en yakın 3 komsu)
model = KNeighborsClassifier(n_neighbors=3)

#modeli eğit 
model.fit(X,y)

# Yeni meyvenin özellikleri
yeni_meyve= [[170,8]]

#tahmin yap 
tahmin = model.predict(yeni_meyve)

#sonucu ekrana yazdır 
print("tahmin edilen meyve:",tahmin[0])