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
