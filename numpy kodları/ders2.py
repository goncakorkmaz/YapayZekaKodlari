#numpy kütüphanesi
import numpy as np
#dizi1 oluşturma
print("dizi1 : ",dizi1)

#dizi2 olusturma
dizi2 = np.array([1,2,3,4,5])
print("dizi2 :", dizi2)

#iki dizziyi toplama
toplam = dizi1 + dizi2
print(toplam)
#ya da 
print("dizilerin toplamı:" , toplam)

#iki diziyi çıkarma 
fark = dizi1 - dizi2 
print("dizilerin farkı : " , fark)

# çarma
carpim = dizi1 * dizi2 
print("dizilerin çarpımı :" , carpim)

#bölme
bölme = dizi1/dizi2
print("bölüm:", bölme)

#ortalama 
ortalama = np.mean(dizi1)
print("dizi1 in ortalaması :" , ortalama)

#dizi1 de ki elemanların toplamı
genel_toplam = np.sum(dizi1)
print(genel_toplam)

#dizinin eleman sayısını bulma
eleman_sayısı = len(dizi1)
print (eleman_sayısı)

#dizinin birinci elemanını bulma
print("ilk eleman :" , dizi1[1])

#dizideki elemanları sıralama
karisik_dizi = np.array([30,20,5,100,35,3])
sirali = np.sort(karisik_dizi)
print("sıralı dizi : " , sirali)

#1 den 200 e kadar 5 er artması
sayilar= np.arrange(1,200,5)
print("sayilar dizi : " , sayilar)

