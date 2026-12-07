import matplotlib.pyplot as plt

# ÇİZGİ GRAFİK

gunler = [1,2,3,4,5] #ünleri temsil eden sayıları listele
satisler = [10,15,8,20,25]   # her güne ait satış miktarlarını belirle

plt.plot(gunler,satisler,marker="o",linestyle="--",color="green")

plt.title("günlük satisler")    #grafiğin başloığını belirler
plt.xlabel("gün")
plt.ylabel("satış")
plt.grid(True)

plt.show()

# SÜTUN GRAFİK

import matplotlib.pyplot as plt


ogrenciler = ["ali","ayse","mehmet","zeynep"]
notlar = [78,85,68,95]

plt.bar(ogrenciler , notlar)      #öğrenci isimlerini ve notlarını kullan

plt.title("öğreci notları")
plt.xlabel("öğrenciler")
plt.ylabel("notlar")

plt.show()

# YATAY SÜTUN GRAFİĞİ 

import matplotlib.pyplot as plt


ogrenciler = ["ali","ayse","mehmet","zeynep"]
notlar = [78,85,68,95]

plt.barh(ogrenciler , notlar)      #öğrenci isimlerini ve notlarını kullan

plt.title("öğreci notları")
plt.xlabel("öğrenciler")
plt.ylabel("notlar")

plt.show()

# KARŞILAŞTIRMA GRAFİK

import matplotlib.pyplot as plt
 
##veriler
aylar = ["ocak","şubat","mart","nisan"]
urun_a = [120,150,180,160]
urun_b = [100,170,140,190]

plt.plot(aylar,urun_a, label="ÜRÜN A")
plt.plot(aylar,urun_b, label="ÜRÜN B")
plt.title("ÜRÜN SATIŞ KARŞILAŞTIRMASI")
plt.xlabel("AYLAR")
plt.ylabel("SATIŞ")
plt.legend()   #açıklama kutusu ekler
plt.grid(True)
plt.show()


# PASTA GRAFİĞİ

import matplotlib.pyplot as plt

dersler = ["python", "matematik", "ingilizce", "veri bilimi"]
saatler = [10, 5, 3, 7]

plt.pie(saatler, labels=dersler , autopct = "%1.1f%%")

plt.title("ders çalışma süreleri")

plt.show()







    







