import matplotlib.pyplot as plt

gunler = [1,2,3,4,5]
sicaklik = [18,21,19,35,22]

plt.plot(gunler,sicaklik)
plt.show()

gunler = ["pzt","sal","çar","per","cum"]
sicaklik = [18,21,19,24,22]

plt.plot(gunler,sicaklik)
plt.title("haftalık sıcaklık")
plt.xlabel("gün")
plt.ylabel("sıcaklık")
plt.grid(True)
plt.show()