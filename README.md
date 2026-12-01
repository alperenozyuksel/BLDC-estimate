# BLDC sargı sıcaklığı tahmini

LSTM, BLDC motorun PWM, akım ve RPM geçmişinden sargı sıcaklığını her saniye tahmin eder. Beş deneyin özgün Excel kayıtları `data/` klasöründedir. NTC ölçümleri eğitim ve hata hesabında kullanılır. Yeni bir kayıttan tahmin almak için zaman, PWM, akım ve RPM yeterlidir.

## Kurulum ve eğitim

Python 3.12 ile depo klasöründe çalıştırın.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
.venv/bin/python estimate.py train data/%100.xlsx data/%70.xlsx data/veri2.xlsx \
  data/%30.xlsx data/%50.xlsx --mixed-current veri2.xlsx --output results
```

Eğitim komutu LSTM ağırlıklarını, hata tablosunu, doğrulama grafiğini ve karşılaştırma için kullanılan termal modeli `results/` klasörüne yazar.

## Yeni kayıttan tahmin

```bash
.venv/bin/python estimate.py predict yeni_kayit.csv --model-dir results --model lstm --output tahmin.csv
```

CSV ve XLSX desteklenir. Gerekli sütunlar `motor_1_pwm`, `motor_1_rpm`, `current_a` ve `timestamp` (ISO 8601) veya `elapsed_s` (saniye). Eğitime eklenen dosyalarda `ntc_temperature_c` de gerekir. Kaydı motor çalışmadan önce başlatın.

## Doğrulama

Her turda bir deneyin tamamı test için ayrıldı, kalan dört deneyle model eğitildi. Beş deneyin eşit ağırlıklı ortalamasında LSTM'nin MAE'si **3,46 °C**, RMSE'si **4,16 °C** ve motor dönerken MAE'si **4,27 °C** oldu.

`veri2.xlsx` için eğitim komutu sayı biçiminde saklanan akım değerlerini 1.000'e böler ve zamanı `timestamp` sütunundan alır. Excel'in tarih olarak sakladığı 18 NTC hücresi geçersiz sıcaklık ölçümü olarak işlenir.

![Beş deneyde NTC ölçümü, LSTM tahmini ve termal model tahmini](docs/validation.png)

## Diğer modelleri karşılaştırma

Yukarıdaki LSTM eğitiminden sonra aşağıdaki komut Linear Regression, ElasticNet,
SVR, Random Forest ve MLP modellerini eğitir ve aynı test dosyalarında karşılaştırır.

```bash
.venv/bin/python compare.py train data/%100.xlsx data/%70.xlsx data/veri2.xlsx \
  data/%30.xlsx data/%50.xlsx --mixed-current veri2.xlsx \
  --reference-predictions results/validation_predictions.csv --output results/comparison
```

Modeller her saniye PWM, RPM ve akımdan türetilen girdileri kullanır. Aday
girdiler akımın karesine bağlı termal birikimleri, farklı sürelerdeki üstel
ortalamaları ve geçmiş ölçümleri içerir. Her test dosyası tümüyle ayrılır.
Özellik grubu ve model ayarları, yalnızca kalan dosyalarda yapılan iç doğrulamayla
seçilir. Ölçekleme her eğitim bölümünde ayrı öğrenilir. SVR eğitiminde hesaplama
süresini sınırlamak için deney başına en fazla 550 zaman noktası kullanılır.
Bütün modeller testte aynı saniyelerde puanlanır.

`summary.csv` deneylere eşit ağırlık veren ortalamaları, `metrics.csv` deney
bazındaki hataları, `selected_parameters.json` seçilen ayarları içerir.
`comparison.png` model karşılaştırmasını, `predictions.pdf` sıcaklık eğrilerini
gösterir. 60 °C ve üzeri hata yalnızca bu sıcaklığa ulaşan deneylerde hesaplanır.

Random Forest genel sıralamada **3,31 °C MAE** ve **3,91 °C RMSE** ile ilk
sırada. 60 °C ve üzerindeki ölçümlerde en düşük MAE **4,95 °C** ile termal
modelde.

[Sonuç özeti](docs/comparison/summary.csv) ·
[Deney bazında hatalar](docs/comparison/metrics.csv) ·
[Karşılaştırma grafiği](docs/comparison/comparison.png) ·
[Sıcaklık eğrileri](docs/comparison/predictions.pdf) ·
[Seçilen ayarlar](docs/comparison/selected_parameters.json)

Beş dosyayla yeniden eğitilen modelleri kullanarak yeni bir kayıt üzerinde tahmin
almak için proje tarafından üretilen `models.joblib` dosyasını kullanın.

```bash
.venv/bin/python compare.py predict yeni_kayit.csv --model elasticnet \
  --models results/comparison/models.joblib --output tahmin.csv
```
