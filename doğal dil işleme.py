
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# ==================================================
# 1. SAYFA AYARLARI
# ==================================================

st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. PROFESYONEL TASARIM
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: #F3F6FC;
    color: #172B4D;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E4EAF4;
}

[data-testid="stSidebar"] h2 {
    color: #1746A2;
    font-weight: 800;
}

[data-testid="stSidebar"] p {
    color: #77869F;
}

.hero {
    background: linear-gradient(110deg,#1266DB,#354DE0,#7444D7);
    border-radius: 22px;
    padding: 32px;
    color: white;
    box-shadow: 0 12px 30px rgba(39,76,180,.17);
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 32px;
    font-weight: 800;
}

.hero p {
    color: #E8EDFF !important;
    line-height: 1.8;
}

.hero-icon {
    font-size: 76px;
    background: rgba(255,255,255,.15);
    border: 2px solid rgba(255,255,255,.3);
    border-radius: 24px;
    width: 110px;
    height: 110px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.section-title {
    font-size: 22px;
    color: #173F91;
    font-weight: 800;
    margin-top: 22px;
    margin-bottom: 5px;
}

.section-desc {
    color: #8290A9;
    font-size: 13px;
    margin-bottom: 15px;
}

.metric-card {
    background: white;
    border: 1px solid #E5EAF4;
    border-radius: 17px;
    padding: 19px;
    box-shadow: 0 4px 15px rgba(30,60,110,.04);
    min-height: 125px;
}

.metric-icon {
    font-size: 25px;
}

.metric-number {
    color: #215BC2;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-label {
    color: #8290A9;
    font-size: 12px;
}

.question-card {
    background: white;
    border: 1px solid #E4EAF5;
    border-radius: 15px;
    padding: 15px;
    text-align: center;
    min-height: 105px;
    box-shadow: 0 3px 12px rgba(30,60,110,.04);
}

.question-card .emoji {
    font-size: 30px;
}

.question-card .qtitle {
    color: #254A91;
    font-size: 13px;
    font-weight: 700;
}

.feature-card {
    background: white;
    border: 1px solid #E4EAF5;
    border-radius: 16px;
    padding: 17px;
    min-height: 105px;
}

.feature-icon {
    font-size: 27px;
}

.feature-title {
    color: #20488E;
    font-size: 14px;
    font-weight: 800;
}

.feature-desc {
    color: #8794AB;
    font-size: 12px;
}

.stButton > button {
    border-radius: 11px;
    border: 1px solid #DCE5F4;
    background: white;
    color: #24509A;
    font-weight: 650;
    min-height: 43px;
    transition: .2s;
}

.stButton > button:hover {
    background: #EAF1FF;
    border-color: #568DF0;
    color: #174EB6;
}

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #E5EAF4;
    border-radius: 16px;
    padding: 15px;
    box-shadow: 0 3px 12px rgba(30,60,110,.04);
}

[data-testid="stChatInput"] {
    border: 2px solid #9AB9F1;
    border-radius: 14px;
    background: white;
}

[data-testid="stChatInput"] textarea {
    color: #173F80;
}

.stTabs [aria-selected="true"] {
    color: #245BC1 !important;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #8A98AF;
    padding: 25px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. CHATBOT BİLGİ TABANI
# ==================================================

knowledge = {

    "Müşteri Analizi": {
        "keywords": [
            "müşteri analizi", "müşteri davranışı",
            "müşteri inceleme", "müşteri verileri",
            "müşterileri analiz", "satın alma alışkanlığı"
        ],
        "answer": """
### 📊 Müşteri Analizi Nedir?

Müşteri analizi, müşterilerin satın alma davranışlarını,
tercihlerini, ihtiyaçlarını ve alışveriş alışkanlıklarını
inceleme sürecidir.

**Müşteri analizi aşamaları:**

1. Müşteri verilerinin toplanması
2. Verilerin temizlenmesi
3. Satın alma davranışlarının incelenmesi
4. Müşterilerin gruplandırılması
5. Sonuçların yorumlanması

**Kullanılabilecek veriler:**
- Satın alma sıklığı
- Harcama miktarı
- Ürün tercihleri
- Web sitesi ziyaretleri
- Müşteri memnuniyeti

**Örnek:** Bir e-ticaret işletmesi, en çok alışveriş
yapan müşterilerini belirleyerek onlara özel kampanyalar
hazırlayabilir.
"""
    },

    "Churn Analizi": {
        "keywords": [
            "churn", "müşteri kaybı", "müşteri terk",
            "müşteri ayrılma", "müşteri bırakma",
            "müşteri kaybetme", "churn rate"
        ],
        "answer": """
### 📉 Churn Analizi Nedir?

Churn analizi, bir işletmenin ürün veya hizmetlerini
kullanmayı bırakan müşterileri incelemesidir.

**Temel amacı:** Müşteri kaybını önceden tahmin etmek
ve kaybı azaltacak stratejiler geliştirmektir.

**Müşteri kaybının nedenleri:**
- Yüksek fiyatlar
- Kötü müşteri deneyimi
- Rakiplerin avantajlı teklifleri
- Teslimat problemleri
- Düşük hizmet kalitesi

**Churn oranı formülü:**

Churn Oranı = Kaybedilen Müşteri / Dönem Başındaki Müşteri × 100

**Örnek:** Dönem başında 1.000 müşterisi olan bir
işletme 100 müşterisini kaybederse churn oranı %10 olur.
"""
    },

    "Makine Öğrenmesi": {
        "keywords": [
            "makine öğrenmesi", "machine learning",
            "yapay zeka algoritma", "random forest",
            "knn", "svm", "naive bayes",
            "decision tree", "karar ağacı"
        ],
        "answer": """
### 🧠 Makine Öğrenmesi Nedir?

Makine öğrenmesi, bilgisayarların verilerden örüntüler
öğrenerek tahmin veya sınıflandırma yapmasını sağlayan
yapay zekâ alanıdır.

**Temel algoritmalar:**

| Algoritma | Kullanım |
|---|---|
| KNN | Benzerlik temelli sınıflandırma |
| Naive Bayes | Olasılıksal sınıflandırma |
| SVM | Sınıflandırma |
| Decision Tree | Karar verme |
| Random Forest | Çoklu karar ağaçlarıyla tahmin |
| Logistic Regression | İkili sınıflandırma |

**E-ticarette kullanım alanları:**
- Müşteri kaybı tahmini
- Ürün öneri sistemleri
- Satış tahmini
- Müşteri segmentasyonu
"""
    },

    "RFM Analizi": {
        "keywords": [
            "rfm", "recency", "frequency", "monetary",
            "müşteri değer", "en değerli müşteri"
        ],
        "answer": """
### 📈 RFM Analizi Nedir?

RFM, müşterilerin alışveriş davranışlarını üç ölçüte
göre değerlendiren bir analiz yöntemidir.

**R - Recency:** Müşterinin son alışverişinden bu yana
geçen süre.

**F - Frequency:** Müşterinin alışveriş yapma sıklığı.

**M - Monetary:** Müşterinin toplam harcama tutarı.

**Örnek müşteri grupları:**
- En değerli müşteriler
- Sadık müşteriler
- Yeni müşteriler
- Kaybedilme riski bulunan müşteriler

RFM analizi, işletmelerin müşterilerine uygun
pazarlama stratejileri geliştirmesine yardımcı olur.
"""
    },

    "Müşteri Segmentasyonu": {
        "keywords": [
            "segmentasyon", "müşteri gruplama",
            "müşteri grupları", "müşterileri gruplandırma",
            "k means", "k-means"
        ],
        "answer": """
### 👥 Müşteri Segmentasyonu Nedir?

Müşteri segmentasyonu, müşterilerin ortak özelliklerine
göre farklı gruplara ayrılmasıdır.

**Segmentasyon ölçütleri:**
- Yaş ve demografik özellikler
- Alışveriş sıklığı
- Harcama miktarı
- Ürün tercihleri
- Müşteri sadakati

**Örnek gruplar:**
1. Yeni müşteriler
2. Sadık müşteriler
3. Yüksek harcama yapanlar
4. Uzun süredir alışveriş yapmayanlar

K-Means algoritması müşteri gruplarını belirlemek
için kullanılabilecek yöntemlerden biridir.
"""
    },

    "Veri Analizi": {
        "keywords": [
            "veri analizi", "veri temizleme",
            "veri görselleştirme", "excel",
            "power bi", "sql", "python",
            "veri seti", "eksik veri"
        ],
        "answer": """
### 📊 Veri Analizi Nedir?

Veri analizi, ham verilerin incelenerek anlamlı
bilgilere ve sonuçlara dönüştürülmesidir.

**Temel aşamalar:**
1. Veri toplama
2. Veri temizleme
3. Veri dönüştürme
4. Veri analizi
5. Görselleştirme
6. Sonuçları yorumlama

**Kullanılan araçlar:**

- Python: Veri işleme ve analiz
- SQL: Veritabanı sorgulama
- Excel: Tablo ve hesaplama
- Power BI: Etkileşimli raporlama

E-ticarette satışları, müşteri davranışlarını ve
ürün performansını değerlendirmek için kullanılır.
"""
    },

    "Müşteri Sadakati": {
        "keywords": [
            "müşteri sadakati", "sadık müşteri",
            "müşteri memnuniyeti", "müşteri bağlılığı",
            "müşteri tutma", "loyalty"
        ],
        "answer": """
### 💙 Müşteri Sadakati Nasıl Artırılır?

Müşteri sadakati, müşterilerin bir işletmeyi tekrar
tercih etme eğilimidir.

**Uygulanabilecek stratejiler:**

1. Kişiselleştirilmiş kampanyalar
2. Sadakat ve puan programları
3. Kaliteli müşteri desteği
4. Hızlı teslimat
5. Müşteri geri bildirimlerini değerlendirme
6. Özel indirim ve avantajlar

Amaç yalnızca yeni müşteri kazanmak değil,
mevcut müşterileri de elde tutmaktır.
"""
    },

    "Doğal Dil İşleme": {
        "keywords": [
            "doğal dil işleme", "nlp",
            "chatbot nasıl çalışır", "metin analizi",
            "duygu analizi"
        ],
        "answer": """
### 💬 Doğal Dil İşleme Nedir?

Doğal Dil İşleme (NLP), bilgisayarların insan dilini
işlemesini, analiz etmesini ve anlamlandırmasını
sağlayan yapay zekâ alanıdır.

**Kullanım alanları:**
- Chatbotlar
- Metin sınıflandırma
- Duygu analizi
- Otomatik çeviri
- Müşteri yorumlarının analizi

Bu projedeki chatbot da kullanıcının yazdığı soruyu
metin işleme yöntemleriyle bilgi tabanındaki
konularla karşılaştırır.
"""
    },

    "E-Ticaret": {
        "keywords": [
            "e ticaret", "eticaret", "online alışveriş",
            "internet mağazası", "dijital mağaza",
            "e ticaret stratejisi"
        ],
        "answer": """
### 🛒 E-Ticaret Nedir?

E-ticaret, ürün ve hizmetlerin internet üzerinden
alınıp satılmasıdır.

**E-ticaret işletmelerinde önemli konular:**

- Ürün yönetimi
- Dijital pazarlama
- Müşteri deneyimi
- Satış analizi
- Stok yönetimi
- Müşteri sadakati
- Sipariş ve teslimat süreçleri

Veri analizi, işletmelerin satış performansını
ve müşteri davranışlarını anlamasına yardımcı olur.
"""
    }
}


# ==================================================
# 4. TF-IDF AKILLI SORU EŞLEŞTİRME
# ==================================================

documents = []
document_categories = []

for category, item in knowledge.items():

    documents.append(
        category + " " +
        " ".join(item["keywords"]) + " " +
        item["answer"]
    )

    document_categories.append(category)


vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    analyzer="word",
    sublinear_tf=True
)

knowledge_matrix = vectorizer.fit_transform(documents)


def get_answer(question):

    q = question.lower().strip()

    if any(word in q for word in [
        "merhaba", "selam", "günaydın",
        "iyi akşamlar", "iyi günler"
    ]):
        return """
### 👋 Merhaba!

E-Ticaret Intelligence Platform'a hoş geldiniz.

Size aşağıdaki konularda yardımcı olabilirim:

- Müşteri analizi
- Churn analizi
- Makine öğrenmesi
- RFM analizi
- Veri analizi
- Müşteri segmentasyonu
- E-ticaret stratejileri

Sorunuzu yazabilir veya konu kartlarından birini seçebilirsiniz.
"""

    if any(word in q for word in [
        "teşekkür", "sağ ol", "sağol"
    ]):
        return "💙 Rica ederim! Başka bir konuda yardımcı olmaktan mutluluk duyarım."

    if q in ["yardım", "help", "ne yapabilirsin"]:
        return """
### 🤖 Size nasıl yardımcı olabilirim?

Müşteri analizi, churn tahmini, RFM, segmentasyon,
makine öğrenmesi, veri analizi ve e-ticaret konularında
bilgi verebilirim.

Daha iyi sonuç için sorunuzda incelemek istediğiniz
konuyu belirtin.
"""

    question_vector = vectorizer.transform([q])

    similarities = cosine_similarity(
        question_vector,
        knowledge_matrix
    )[0]

    best_index = int(np.argmax(similarities))
    best_score = similarities[best_index]

    # Belirsiz sorularda yanlış cevap vermemek için eşik
    if best_score < 0.075:

        return """
### 🔎 Sorunuzu tam olarak eşleştiremedim.

Size yardımcı olabileceğim konular:

- 📊 Müşteri analizi
- 📉 Churn analizi
- 🧠 Makine öğrenmesi
- 📈 RFM analizi
- 👥 Müşteri segmentasyonu
- 💻 Veri analizi
- 🛒 E-ticaret

Sorunuzu biraz daha ayrıntılı yazmayı deneyebilirsiniz.
"""

    category = document_categories[best_index]

    return knowledge[category]["answer"]


# ==================================================
# 5. ÖRNEK MÜŞTERİ VERİLERİ
# ==================================================

@st.cache_data
def create_data():

    np.random.seed(42)

    n = 1200

    tenure = np.random.randint(1, 61, n)
    spend = np.random.uniform(100, 2500, n)
    support = np.random.poisson(2, n)
    late = np.random.poisson(1, n)
    satisfaction = np.random.randint(1, 6, n)
    purchases = np.random.poisson(5, n) + 1

    risk = (
        -2.0
        - 0.025 * tenure
        - 0.20 * satisfaction
        + 0.35 * support
        + 0.40 * late
        - 0.08 * purchases
    )

    probability = 1 / (1 + np.exp(-risk))

    churn = np.random.binomial(1, probability)

    return pd.DataFrame({
        "Müşteri Süresi": tenure,
        "Aylık Harcama": spend.round(2),
        "Destek Talebi": support,
        "Geciken Ödeme": late,
        "Memnuniyet": satisfaction,
        "Alışveriş Sayısı": purchases,
        "Churn": churn
    })


df = create_data()

FEATURES = [
    "Müşteri Süresi",
    "Aylık Harcama",
    "Destek Talebi",
    "Geciken Ödeme",
    "Memnuniyet",
    "Alışveriş Sayısı"
]

X = df[FEATURES]
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


@st.cache_resource
def create_model():

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=7,
        class_weight="balanced",
        random_state=42
    )

    clf.fit(X_train, y_train)

    return clf


model = create_model()

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


# ==================================================
# 6. SOHBET GEÇMİŞİ
# ==================================================

if "chats" not in st.session_state:

    st.session_state.chats = {
        "Sohbet 1": []
    }

if "active_chat" not in st.session_state:
    st.session_state.active_chat = "Sohbet 1"


def messages():
    return st.session_state.chats[
        st.session_state.active_chat
    ]


def create_chat():

    name = f"Sohbet {len(st.session_state.chats) + 1}"

    st.session_state.chats[name] = []
    st.session_state.active_chat = name


def send_question(question):

    if not question.strip():
        return

    messages().append({
        "role": "user",
        "content": question
    })

    answer = get_answer(question)

    messages().append({
        "role": "assistant",
        "content": answer
    })


# ==================================================
# 7. SOL MENÜ
# ==================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;padding:12px;">
        <div style="font-size:52px;">💎</div>
        <h2>E-COMMERCE AI</h2>
        <p>Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 💬 Sohbet Yönetimi")

    if st.button("＋ Yeni Sohbet", use_container_width=True):

        create_chat()
        st.rerun()

    for name in list(st.session_state.chats.keys()):

        if st.button(
            ("🔵 " if name == st.session_state.active_chat else "💬 ") + name,
            key="chat_" + name,
            use_container_width=True
        ):

            st.session_state.active_chat = name
            st.rerun()

    if st.button("🗑️ Bu Sohbeti Sil", use_container_width=True):

        del st.session_state.chats[
            st.session_state.active_chat
        ]

        if not st.session_state.chats:
            st.session_state.chats = {"Sohbet 1": []}

        st.session_state.active_chat = list(
            st.session_state.chats.keys()
        )[0]

        st.rerun()

    st.divider()

    st.markdown("### 📚 Bilgi Kategorileri")

    sidebar_topics = [
        ("📊 Müşteri Analizi", "Müşteri Analizi"),
        ("📉 Churn Analizi", "Churn Analizi"),
        ("🧠 Makine Öğrenmesi", "Makine Öğrenmesi"),
        ("📈 RFM Analizi", "RFM Analizi"),
        ("👥 Segmentasyon", "Müşteri Segmentasyonu"),
        ("💻 Veri Analizi", "Veri Analizi"),
        ("💙 Müşteri Sadakati", "Müşteri Sadakati"),
        ("🛒 E-Ticaret", "E-Ticaret")
    ]

    for label, category in sidebar_topics:

        if st.button(label, key="side_" + category, use_container_width=True):

            send_question(category)
            st.rerun()

    st.divider()

    st.caption("💙 API'siz yerel bilgi sistemi")


# ==================================================
# 8. ÜST BAŞLIK
# ==================================================

st.markdown("""
<div class="hero">
    <div style="display:flex;align-items:center;gap:25px;">
        <div class="hero-icon">🤖</div>
        <div style="flex:1;">
            <h1>E-Commerce Intelligence Platform</h1>
            <p>
                Müşteri verilerini keşfedin, analiz edin ve
                veriye dayalı kararlarla işletmenizi geliştirin.
                Akıllı asistanınız her zaman yanınızda.
            </p>
            <span style="background:white;color:#3454C4;padding:8px 14px;border-radius:20px;font-size:12px;font-weight:bold;">
                ✨ SMART CUSTOMER ANALYTICS
            </span>
        </div>
        <div style="font-size:70px;">🛒📊</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 9. GÖSTERGELER
# ==================================================

st.markdown(
    '<div class="section-title">Genel Bakış</div>',
    unsafe_allow_html=True
)

metrics = st.columns(4)

metric_items = [
    ("👥", f"{len(df):,}", "Örnek Müşteri"),
    ("📉", f"%{df.Churn.mean()*100:.1f}", "Churn Oranı"),
    ("💰", f"{df['Aylık Harcama'].mean():,.0f} TL", "Ortalama Harcama"),
    ("🎯", f"%{accuracy*100:.1f}", "Model Test Doğruluğu")
]

for col, (icon, number, label) in zip(metrics, metric_items):

    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-number">{number}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Gösterilen müşteri verileri uygulama için üretilmiş sentetik örnek verilerdir."
)


# ==================================================
# 10. SEKME YAPISI
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "💬 AI Asistan",
    "📉 Churn Tahmini",
    "📊 Veri Analizi"
])


# ==================================================
# 11. AI ASİSTAN
# ==================================================

with tab1:

    st.markdown(
        '<div class="section-title">Akıllı Asistan</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-desc">Bir konu seçin veya sorunuzu yazarak başlayın.</div>',
        unsafe_allow_html=True
    )

    quick = [
        ("🔍", "Müşteri analizi nasıl yapılır?"),
        ("📉", "Churn analizi nedir?"),
        ("🧠", "Makine öğrenmesi nedir?"),
        ("📈", "RFM analizi nedir?"),
        ("👥", "Müşteri segmentasyonu nedir?")
    ]

    cols = st.columns(5)

    for i, (emoji, question) in enumerate(quick):

        with cols[i]:

            st.markdown(f"""
            <div class="question-card">
                <div class="emoji">{emoji}</div>
                <div class="qtitle">{question}</div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Soruyu Aç", key=f"quick_{i}", use_container_width=True):

                send_question(question)
                st.rerun()

    st.divider()

    if not messages():

        with st.container(border=True):

            st.markdown("### 🤖 Merhaba, hoş geldiniz!")

            st.write(
                "Ben E-Commerce Intelligence Asistanıyım. "
                "Müşteri analizi, churn, veri analizi ve "
                "makine öğrenmesi konularında bilgi verebilirim."
            )

            st.info("Başlamak için yukarıdaki butonlardan birini seçin.")

    for msg in messages():

        with st.chat_message(
            msg["role"],
            avatar="👤" if msg["role"] == "user" else "🤖"
        ):

            st.markdown(msg["content"])

    prompt = st.chat_input("Sorunuzu buraya yazın...")

    if prompt:

        send_question(prompt)
        st.rerun()


# ==================================================
# 12. CHURN TAHMİNİ
# ==================================================

with tab2:

    st.markdown(
        '<div class="section-title">Müşteri Kaybı Tahmini</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-desc">Random Forest algoritması ile örnek müşteri kayıp riskini inceleyin.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Bu model sentetik verilerle eğitilmiştir. "
        "Gerçek işletme performansını temsil etmez."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### 👤 Müşteri Bilgileri")

        tenure = st.number_input(
            "Müşteri süresi (ay)", 1, 120, 12
        )

        spend = st.number_input(
            "Aylık harcama (TL)", 0.0, 100000.0, 750.0
        )

        support = st.number_input(
            "Destek talebi sayısı", 0, 50, 2
        )

        late = st.number_input(
            "Geciken ödeme sayısı", 0, 50, 1
        )

        satisfaction = st.slider(
            "Müşteri memnuniyeti", 1, 5, 3
        )

        purchases = st.number_input(
            "Alışveriş sayısı", 0, 500, 5
        )

        predict = st.button(
            "🔍 Tahmin Et",
            type="primary",
            use_container_width=True
        )

    with c2:

        st.markdown("### 🎯 Tahmin Sonucu")

        if predict:

            customer = pd.DataFrame([[
                tenure, spend, support, late,
                satisfaction, purchases
            ]], columns=FEATURES)

            risk = model.predict_proba(customer)[0][
                list(model.classes_).index(1)
            ]

            prediction = model.predict(customer)[0]

            st.metric(
                "Tahmini kayıp olasılığı",
                f"%{risk*100:.1f}"
            )

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk*100,
                number={"suffix": "%"},
                title={"text": "Churn Riski"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#356BEA"},
                    "steps": [
                        {"range": [0, 30], "color": "#C9F0DF"},
                        {"range": [30, 60], "color": "#FFE8AE"},
                        {"range": [60, 100], "color": "#FFD3DF"}
                    ]
                }
            ))

            fig.update_layout(
                height=280,
                margin=dict(l=20,r=20,t=45,b=10)
            )

            st.plotly_chart(fig, use_container_width=True)

            if prediction == 1:
                st.error("⚠️ Model müşteriyi kayıp riski yüksek olarak sınıflandırdı.")
            else:
                st.success("✅ Model müşteriyi kayıp riski düşük olarak sınıflandırdı.")

            st.markdown("**Öneriler**")

            if risk >= 0.60:
                st.write(
                    "- Müşteriye özel kampanya sunun.\n"
                    "- Müşteri memnuniyetini araştırın.\n"
                    "- Müşteri destek ekibiyle iletişim kurun."
                )
            else:
                st.write(
                    "- Sadakat programları sunun.\n"
                    "- Kişiselleştirilmiş teklifler geliştirin.\n"
                    "- Müşteri ilişkilerini sürdürün."
                )

        else:

            st.markdown("""
            <div class="metric-card" style="text-align:center;padding:45px 15px;">
                <div style="font-size:65px;">🔮</div>
                <h3 style="color:#2458B4;">Tahmin bekleniyor</h3>
                <p class="metric-label">Müşteri bilgilerini girerek analizi başlatın.</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ⚙️ Model Performansı")

    p1, p2, p3 = st.columns(3)

    p1.metric("Algoritma", "Random Forest")
    p2.metric("Test doğruluğu", f"%{accuracy*100:.1f}")
    p3.metric("Test verisi", str(len(X_test)))

    with st.expander("Karışıklık matrisi"):

        cm = confusion_matrix(y_test, y_pred)

        fig = px.imshow(
            cm,
            text_auto=True,
            x=["Kayıp Yok", "Kayıp Var"],
            y=["Gerçek Kayıp Yok", "Gerçek Kayıp Var"],
            color_continuous_scale="Blues"
        )

        st.plotly_chart(fig, use_container_width=True)


# ==================================================
# 13. VERİ ANALİZİ
# ==================================================

with tab3:

    st.markdown(
        '<div class="section-title">Müşteri Veri Analizi</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-desc">Müşteri davranışlarını grafikler ve göstergelerle inceleyin.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Aşağıdaki grafikler uygulamanın oluşturduğu örnek veri setini kullanır."
    )

    a1, a2 = st.columns(2)

    with a1:

        pie_data = df["Churn"].value_counts().rename(
            index={0: "Müşteri Kaldı", 1: "Müşteri Kaybedildi"}
        ).reset_index()

        pie_data.columns = ["Durum", "Sayı"]

        fig1 = px.pie(
            pie_data,
            names="Durum",
            values="Sayı",
            hole=.55,
            title="Müşteri Kayıp Dağılımı",
            color_discrete_sequence=["#3678E9", "#F17A9D"]
        )

        st.plotly_chart(fig1, use_container_width=True)

    with a2:

        fig2 = px.histogram(
            df,
            x="Aylık Harcama",
            color=df["Churn"].map({
                0: "Müşteri Kaldı",
                1: "Müşteri Kaybedildi"
            }),
            nbins=25,
            title="Harcama Dağılımı",
            color_discrete_sequence=["#3978E8", "#F28BAA"]
        )

        st.plotly_chart(fig2, use_container_width=True)

    a3, a4 = st.columns(2)

    with a3:

        satisfaction_data = df.groupby(
            "Memnuniyet"
        )["Churn"].mean().reset_index()

        satisfaction_data["Kayıp Oranı (%)"] = (
            satisfaction_data["Churn"] * 100
        )

        fig3 = px.bar(
            satisfaction_data,
            x="Memnuniyet",
            y="Kayıp Oranı (%)",
            title="Memnuniyete Göre Kayıp Oranı",
            color="Kayıp Oranı (%)",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(fig3, use_container_width=True)

    with a4:

        fig4 = px.scatter(
            df,
            x="Müşteri Süresi",
            y="Aylık Harcama",
            color=df["Churn"].map({
                0: "Müşteri Kaldı",
                1: "Müşteri Kaybedildi"
            }),
            title="Müşteri Süresi ve Harcama İlişkisi",
            color_discrete_sequence=["#3978E8", "#F28BAA"]
        )

        st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    st.markdown("### 📋 Müşteri Veri Tablosu")

    st.dataframe(
        df.head(50),
        use_container_width=True,
        hide_index=True
    )

    csv = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "📥 Verileri CSV Olarak İndir",
        csv,
        "musteri_verileri.csv",
        "text/csv",
        use_container_width=True
    )


# ==================================================
# 14. ALT BİLGİ
# ==================================================

st.markdown("""
<div class="footer">
    💎 E-COMMERCE INTELLIGENCE PLATFORM
    <br>
    Customer Analytics • Machine Learning • Data Intelligence
    <br><br>
    Python | Streamlit | Scikit-learn | Plotly
</div>
""", unsafe_allow_html=True)
