# Titanic - Machine Learning

Kaggle Titanic yarışması için hazırlanmış makine öğrenmesi projesi. Üç farklı model karşılaştırılarak en iyi performans gösteren model seçilir ve tahminler `titanic_submission.csv` dosyasına yazılır.

## GitHub'a Yükleme

1. [GitHub](https://github.com/new) üzerinde yeni bir repo oluştur (ör: `titanic`)
2. Repo URL'ini ekleyip push et:

```bash
git remote add origin https://github.com/KULLANICI_ADIN/titanic.git
git branch -M main
git push -u origin main
```

## Proje Yapısı

```
titanic/
├── datasets/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── titanic.py
├── titanic_submission.csv
├── requirements.txt
└── README.md
```

> **Not:** Veri setlerini [Kaggle Titanic](https://www.kaggle.com/c/titanic/data) sayfasından indirip `datasets/` klasörüne koyun.

## Kurulum

```bash
git clone https://github.com/username/titanic.git
cd titanic

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
python titanic.py
```

## Çıktı Örneği

Script çalıştırıldığında üç model eğitilir ve validation seti üzerinde değerlendirilir:

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 0.8436   |
| Random Forest       | 0.8101   |
| Gradient Boosting   | 0.8268   |

**En iyi model:** Logistic Regression (84.36% accuracy)

### Logistic Regression Detayları

```
              precision    recall  f1-score   support

           0       0.85      0.90      0.88       110
           1       0.83      0.75      0.79        69

    accuracy                           0.84       179
   macro avg       0.84      0.83      0.83       179
weighted avg       0.84      0.84      0.84       179

[[99 11]
 [17 52]]
```

Çalışma sonunda `titanic_submission.csv` dosyası oluşturulur.

## Özellik Mühendisliği

- **FamilySize:** SibSp + Parch + 1
- **IsAlone:** Yolcunun yalnız olup olmadığı
- **Title:** İsimden çıkarılan unvan (Mr, Mrs, Miss, Rare vb.)

## Modeller

- Logistic Regression
- Random Forest (100 ağaç)
- Gradient Boosting

En yüksek accuracy veren model otomatik seçilir ve test seti tahminleri bu model ile üretilir.
