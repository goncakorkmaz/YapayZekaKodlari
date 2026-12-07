#Ağırlıklı Toplam Hesaplama 
"""calisma_saati = 3
tekrar_sayisi = 2 
agirlik1 = 0.6
agirlik2 = 0.4
bias = 0.5
z = (calisma_saati*agirlik1)+(tekrar_sayisi*agirlik2)+bias
print("ağırlıklı toplam",z)"""


"""x1 = 3
x2 = 2
w1 = 0.6
w2= 0.4
b = 0.5

z= (x1*w1)+(x2*w2)+b
print("ağırlıklı toplam",z)"""


#yapay nöron, girdi, ağırlık, bias, çıktı
#girdi değerlerini klavyeden alalım

x1 = float(input("birinci girdi değerini giriniz: "))
x2 = float(input("ikinci girdi değerlerini giriniz "))

#ağırlık değerlerini klavyeden alalım
w1 = float(input("birinci ağırlık değerini giriniz "))
w2 = float(input("ikinci ağırlık değerini giriniz "))

#bias değerini klavyeden alalım
b = float(input("bias değerini giriniz "))

#nöronun ağırlıklı toplamını hesaplayalım 
z = (x1*w1)+(x2*w2)+b
print("ağırlıklı toplam", round(z,2))


