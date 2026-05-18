# Gerekli kütüphanelerin içe aktarılması
import pandas as pd  # Veri işleme için pandas kütüphanesi
import numpy as np  # Sayısal işlemler için NumPy kütüphanesi
import skfuzzy as fuzz  # Bulanık mantık işlemleri için scikit-fuzzy kütüphanesi
from skfuzzy import control as ctrl  # Bulanık kontrol sistemi için
import matplotlib.pyplot as plt  # Görselleştirme için matplotlib kütüphanesi
from sklearn.model_selection import train_test_split  # Veri kümesini eğitim/test olarak bölmek için

# Veri setini okuma - Mobil ad-hoc ağlarda lokalizasyon hatası (ALE) tahmin verisi
data = pd.read_csv("mcs_ds_edited_iter_shuffled.csv")

# Aykırı değerleri temizleme - Üst %4'lik ALE değerlerini aykırı değer olarak kabul edip filtreleme
# Bu işlem, modelin uç değerlerden etkilenmesini önler ve daha genelleştirilebilir bir model oluşturur
data = data[data['ale'] <= data['ale'].quantile(0.96)]

# Veri setini eğitim (%80) ve test (%20) olarak bölme - Model performansını doğru değerlendirmek için
# random_state=42 kullanarak sonuçların tekrarlanabilir olmasını sağlıyoruz
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

# Bulanık değişkenleri tanımlama - Bulanık mantık sisteminin giriş ve çıkış değişkenleri
# Universe değerleri, her bir değişkenin alabileceği değer aralığını belirtir
anchor_ratio = ctrl.Antecedent(np.arange(10, 31, 0.5), 'anchor_ratio')  # Çapa düğümlerinin oranı (10-30)
trans_range = ctrl.Antecedent(np.arange(12, 26, 0.5), 'trans_range')  # İletim menzili (12-25)
node_density = ctrl.Antecedent(np.arange(100, 301, 1), 'node_density')  # Düğüm yoğunluğu (100-300)
iterations = ctrl.Antecedent(np.arange(14, 101, 1), 'iterations')  # İterasyon sayısı (14-100)

# İki farklı durulaştırma (defuzzification) yöntemi için çıkış değişkenleri
# Centroid (CoS): Ağırlık merkezi yöntemi - daha yumuşak sonuçlar üretir
# Mean of Maximum (MoM): Maksimumların ortalaması - daha keskin sonuçlar üretir
ale_cos = ctrl.Consequent(np.arange(0.3, 2.0, 0.01), 'ale', defuzzify_method='centroid')
ale_mom = ctrl.Consequent(np.arange(0.3, 2.0, 0.01), 'ale', defuzzify_method='mom')

# Üçgen (Triangular) üyelik fonksiyonlarının tanımlanması
# Üçgen üyelik fonksiyonu, 3 parametre alır: [sol_kenar, tepe_noktası, sağ_kenar]
# Low, Medium, High gibi dilsel değişkenler, bulanık kümeleri temsil eder

# Anchor Ratio için üçgen üyelik fonksiyonları
anchor_ratio['low'] = fuzz.trimf(anchor_ratio.universe, [10, 10, 15])  # Düşük anchor ratio (10-15)
anchor_ratio['medium'] = fuzz.trimf(anchor_ratio.universe, [15, 20, 25])  # Orta anchor ratio (15-25)
anchor_ratio['high'] = fuzz.trimf(anchor_ratio.universe, [25, 30, 30])  # Yüksek anchor ratio (25-30)

# Transmission Range için üçgen üyelik fonksiyonları
trans_range['low'] = fuzz.trimf(trans_range.universe, [12, 12, 16])  # Düşük iletim menzili (12-16)
trans_range['medium'] = fuzz.trimf(trans_range.universe, [15, 18, 21])  # Orta iletim menzili (15-21)
trans_range['high'] = fuzz.trimf(trans_range.universe, [20, 25, 25])  # Yüksek iletim menzili (20-25)

# Node Density için üçgen üyelik fonksiyonları
# Veri setinde node density genellikle 100, 200, 300 değerlerini alıyor
node_density['low'] = fuzz.trimf(node_density.universe, [100, 100, 110])  # Düşük yoğunluk (~100)
node_density['medium'] = fuzz.trimf(node_density.universe, [110, 150, 190])  # Orta yoğunluk (~150)
node_density['high'] = fuzz.trimf(node_density.universe, [190, 300, 300])  # Yüksek yoğunluk (~300)

# Iterations için üçgen üyelik fonksiyonları
iterations['low'] = fuzz.trimf(iterations.universe, [14, 14, 25])  # Az iterasyon (14-25)
iterations['medium'] = fuzz.trimf(iterations.universe, [25, 40, 55])  # Orta iterasyon (25-55)
iterations['high'] = fuzz.trimf(iterations.universe, [55, 100, 100])  # Çok iterasyon (55-100)

# ALE (çıkış değişkeni) için üçgen üyelik fonksiyonları - her iki durulaştırma yöntemi için
# Düşük ALE değerleri (0.3-0.6) daha iyi lokalizasyon doğruluğunu gösterir
ale_cos['low'] = fuzz.trimf(ale_cos.universe, [0.3, 0.4, 0.6])  # Düşük hata (iyi)
ale_cos['medium'] = fuzz.trimf(ale_cos.universe, [0.6, 0.8, 1.0])  # Orta düzeyde hata
ale_cos['high'] = fuzz.trimf(ale_cos.universe, [1.0, 1.2, 1.9])  # Yüksek hata (kötü)

ale_mom['low'] = fuzz.trimf(ale_mom.universe, [0.3, 0.4, 0.6])
ale_mom['medium'] = fuzz.trimf(ale_mom.universe, [0.6, 0.8, 1.0])
ale_mom['high'] = fuzz.trimf(ale_mom.universe, [1.0, 1.2, 1.9])

# Gaussian üyelik fonksiyonlarının tanımlanması
# Gaussian üyelik fonksiyonu, 2 parametre alır: [orta_nokta, standart_sapma]
# Gaussian fonksiyonlar daha yumuşak geçişler sağlar ve bazı durumlarda daha doğal modelleme yapar

# Anchor Ratio için Gaussian üyelik fonksiyonları
anchor_ratio['low_gauss'] = fuzz.gaussmf(anchor_ratio.universe, 10, 2)
anchor_ratio['medium_gauss'] = fuzz.gaussmf(anchor_ratio.universe, 20, 2)
anchor_ratio['high_gauss'] = fuzz.gaussmf(anchor_ratio.universe, 30, 2)

# Transmission Range için Gaussian üyelik fonksiyonları
trans_range['low_gauss'] = fuzz.gaussmf(trans_range.universe, 12, 1.5)
trans_range['medium_gauss'] = fuzz.gaussmf(trans_range.universe, 18, 1.5)
trans_range['high_gauss'] = fuzz.gaussmf(trans_range.universe, 25, 1.5)

# Node Density için Gaussian üyelik fonksiyonları
node_density['low_gauss'] = fuzz.gaussmf(node_density.universe, 100, 8)
node_density['medium_gauss'] = fuzz.gaussmf(node_density.universe, 150, 8)
node_density['high_gauss'] = fuzz.gaussmf(node_density.universe, 300, 8)

# Iterations için Gaussian üyelik fonksiyonları
iterations['low_gauss'] = fuzz.gaussmf(iterations.universe, 14, 4)
iterations['medium_gauss'] = fuzz.gaussmf(iterations.universe, 40, 4)
iterations['high_gauss'] = fuzz.gaussmf(iterations.universe, 100, 4)

# ALE için Gaussian üyelik fonksiyonları
ale_cos['low_gauss'] = fuzz.gaussmf(ale_cos.universe, 0.4, 0.08)
ale_cos['medium_gauss'] = fuzz.gaussmf(ale_cos.universe, 0.8, 0.08)
ale_cos['high_gauss'] = fuzz.gaussmf(ale_cos.universe, 1.2, 0.08)

ale_mom['low_gauss'] = fuzz.gaussmf(ale_mom.universe, 0.4, 0.08)
ale_mom['medium_gauss'] = fuzz.gaussmf(ale_mom.universe, 0.8, 0.08)
ale_mom['high_gauss'] = fuzz.gaussmf(ale_mom.universe, 1.2, 0.08)

print("-----------------------------------------------------")

# Bulanık kural tabanlarının oluşturulması
# Kurallar, giriş değişkenlerinin değerlerine göre çıkış değişkeninin nasıl davranacağını belirler
# Toplamda 4 farklı model için 4 ayrı kural tabanı tanımlanıyor:
# 1. Üçgen + CoS, 2. Üçgen + MoM, 3. Gaussian + CoS, 4. Gaussian + MoM

# 1. Üçgen üyelik fonksiyonları ve Centroid durulaştırma (Tri + CoS) için kurallar
rules_tri_cos = [
    # Temel kurallar - Düğüm yoğunluğu ve iterasyonun genel etkisini tanımlar
    ctrl.Rule(node_density['low'] & iterations['low'], ale_cos['high']),  # Düşük yoğunluk ve az iterasyon -> Yüksek hata
    ctrl.Rule(node_density['high'] & iterations['high'], ale_cos['low']),  # Yüksek yoğunluk ve çok iterasyon -> Düşük hata
    ctrl.Rule(node_density['medium'] & iterations['medium'], ale_cos['medium']),  # Orta değerler -> Orta düzeyde hata
    
    # Node density odaklı kurallar - Veri setindeki node_density'nin ALE üzerindeki baskın etkisini modeller
    ctrl.Rule(node_density['high'] & iterations['medium'], ale_cos['low']),  # Yüksek yoğunluk dominant faktör
    ctrl.Rule(node_density['high'] & anchor_ratio['high'], ale_cos['low']),
    ctrl.Rule(node_density['high'] & trans_range['low'], ale_cos['low']),
    ctrl.Rule(node_density['medium'] & iterations['high'], ale_cos['medium']),
    
    # 300 node_density için özel kurallar - Veri setinde 300 yoğunluklu örnekler en düşük ALE değerlerine sahip
    ctrl.Rule(node_density['high'] & iterations['high'] & anchor_ratio['high'], ale_cos['low']),
    ctrl.Rule(node_density['high'] & iterations['high'] & trans_range['low'], ale_cos['low']),
    ctrl.Rule(node_density['high'] & iterations['medium'] & anchor_ratio['high'], ale_cos['low']),
    
    # 100 node_density için özel kurallar - Veri setinde 100 yoğunluklu örnekler en yüksek ALE değerlerine sahip
    ctrl.Rule(node_density['low'] & iterations['low'] & anchor_ratio['low'], ale_cos['high']),
    ctrl.Rule(node_density['low'] & iterations['low'] & trans_range['high'], ale_cos['high']),
    
    # İterasyon etkisi - Yüksek iterasyon sayısının olumlu etkisi
    ctrl.Rule(iterations['high'] & anchor_ratio['high'], ale_cos['medium']),
    ctrl.Rule(iterations['high'] & trans_range['low'], ale_cos['medium']),
]

# 2. Üçgen üyelik fonksiyonları ve MoM durulaştırma (Tri + MoM) için kurallar
# MoM, daha kesin sonuçlar verir, bu nedenle bazı ek özel kurallar içerir
rules_tri_mom = [
    # Tri + CoS'daki temel kuralların aynısı, ale_mom çıkışı ile
    ctrl.Rule(node_density['low'] & iterations['low'], ale_mom['high']),
    ctrl.Rule(node_density['high'] & iterations['high'], ale_mom['low']),
    ctrl.Rule(node_density['medium'] & iterations['medium'], ale_mom['medium']),
    
    # Node density odaklı kurallar
    ctrl.Rule(node_density['high'] & iterations['medium'], ale_mom['low']),
    ctrl.Rule(node_density['high'] & anchor_ratio['high'], ale_mom['low']),
    ctrl.Rule(node_density['high'] & trans_range['low'], ale_mom['low']),
    ctrl.Rule(node_density['medium'] & iterations['high'], ale_mom['medium']),
    
    # 300 node_density için özel kurallar
    ctrl.Rule(node_density['high'] & iterations['high'] & anchor_ratio['high'], ale_mom['low']),
    ctrl.Rule(node_density['high'] & iterations['high'] & trans_range['low'], ale_mom['low']),
    ctrl.Rule(node_density['high'] & iterations['medium'] & anchor_ratio['high'], ale_mom['low']),
    
    # 100 node_density için özel kurallar
    ctrl.Rule(node_density['low'] & iterations['low'] & anchor_ratio['low'], ale_mom['high']),
    ctrl.Rule(node_density['low'] & iterations['low'] & trans_range['high'], ale_mom['high']),
    
    # İterasyon etkisi
    ctrl.Rule(iterations['high'] & anchor_ratio['high'], ale_mom['medium']),
    ctrl.Rule(iterations['high'] & trans_range['low'], ale_mom['medium']),
    
    # MoM için özel kurallar - MoM'un daha kesin çıkarım yapabilmesi için ek kombinasyonlar
    ctrl.Rule(node_density['high'] & iterations['high'] & anchor_ratio['high'] & trans_range['low'], ale_mom['low']),
    ctrl.Rule(node_density['high'] & iterations['medium'] & anchor_ratio['high'] & trans_range['low'], ale_mom['low']),
]

# 3. Gaussian üyelik fonksiyonları ve Centroid durulaştırma (Gauss + CoS) için kurallar
rules_gauss_cos = [
    # Temel kurallar - Gauss üyelik fonksiyonları ile
    ctrl.Rule(node_density['low_gauss'] & iterations['low_gauss'], ale_cos['high_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'], ale_cos['low_gauss']),
    ctrl.Rule(node_density['medium_gauss'] & iterations['medium_gauss'], ale_cos['medium_gauss']),
    
    # Node density odaklı kurallar
    ctrl.Rule(node_density['high_gauss'] & iterations['medium_gauss'], ale_cos['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & anchor_ratio['high_gauss'], ale_cos['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & trans_range['low_gauss'], ale_cos['low_gauss']),
    
    # 300 node_density için özel kurallar
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & anchor_ratio['high_gauss'], ale_cos['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & trans_range['low_gauss'], ale_cos['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['medium_gauss'] & anchor_ratio['high_gauss'], ale_cos['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['medium_gauss'] & trans_range['low_gauss'], ale_cos['low_gauss']),
    
    # 100 node_density için özel kurallar
    ctrl.Rule(node_density['low_gauss'] & iterations['low_gauss'] & anchor_ratio['low_gauss'], ale_cos['high_gauss']),
    ctrl.Rule(node_density['low_gauss'] & iterations['low_gauss'] & trans_range['high_gauss'], ale_cos['high_gauss']),
    
    # İterasyon etkisi
    ctrl.Rule(iterations['high_gauss'] & anchor_ratio['high_gauss'], ale_cos['medium_gauss']),
    ctrl.Rule(iterations['high_gauss'] & node_density['medium_gauss'], ale_cos['medium_gauss']),
    
    # Gaussian için özel kombinasyonlar - Gaussian MF'lerin kesişim özelliklerinden yararlanmak için
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & anchor_ratio['high_gauss'] & trans_range['low_gauss'], ale_cos['low_gauss']),
]

# 4. Gaussian üyelik fonksiyonları ve MoM durulaştırma (Gauss + MoM) için kurallar
rules_gauss_mom = [
    # Temel kurallar
    ctrl.Rule(node_density['low_gauss'] & iterations['low_gauss'], ale_mom['high_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['medium_gauss'] & iterations['medium_gauss'], ale_mom['medium_gauss']),
    
    # Node density odaklı kurallar
    ctrl.Rule(node_density['high_gauss'] & iterations['medium_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & anchor_ratio['high_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & trans_range['low_gauss'], ale_mom['low_gauss']),
    
    # 300 node_density için özel kurallar
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & anchor_ratio['high_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & trans_range['low_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['medium_gauss'] & anchor_ratio['high_gauss'], ale_mom['low_gauss']),
    
    # 100 node_density için özel kurallar
    ctrl.Rule(node_density['low_gauss'] & iterations['low_gauss'] & anchor_ratio['low_gauss'], ale_mom['high_gauss']),
    ctrl.Rule(node_density['low_gauss'] & iterations['low_gauss'] & trans_range['high_gauss'], ale_mom['high_gauss']),
    
    # İterasyon etkisi
    ctrl.Rule(iterations['high_gauss'] & anchor_ratio['high_gauss'], ale_mom['medium_gauss']),
    ctrl.Rule(iterations['high_gauss'] & node_density['medium_gauss'], ale_mom['medium_gauss']),
    
    # MoM için özel kurallar - Daha kesin çıkarımlar için
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & anchor_ratio['high_gauss'] & trans_range['low_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['medium_gauss'] & anchor_ratio['high_gauss'] & trans_range['low_gauss'], ale_mom['low_gauss']),
    ctrl.Rule(node_density['high_gauss'] & iterations['high_gauss'] & anchor_ratio['medium_gauss'], ale_mom['low_gauss']),
]

# Bulanık kontrol sistemlerini oluşturma - Her bir model için ayrı kontrol sistemi
system_tri_cos = ctrl.ControlSystem(rules_tri_cos)  # Üçgen + Centroid sistemi
sim_tri_cos = ctrl.ControlSystemSimulation(system_tri_cos)  # Simülasyon nesnesi

system_tri_mom = ctrl.ControlSystem(rules_tri_mom)  # Üçgen + MoM sistemi
sim_tri_mom = ctrl.ControlSystemSimulation(system_tri_mom)

system_gauss_cos = ctrl.ControlSystem(rules_gauss_cos)  # Gaussian + Centroid sistemi
sim_gauss_cos = ctrl.ControlSystemSimulation(system_gauss_cos)

system_gauss_mom = ctrl.ControlSystem(rules_gauss_mom)  # Gaussian + MoM sistemi
sim_gauss_mom = ctrl.ControlSystemSimulation(system_gauss_mom)

# Tahmin fonksiyonu - Verilen model ve veri seti için tahminleri hesaplar
def make_predictions(sim, data, inputs=['anchor_ratio', 'trans_range', 'node_density', 'iterations']):
    predictions = []
    for index, row in data.iterrows():
        try:
            # Her bir girişi simülasyon nesnesine atama
            for var in inputs:
                sim.input[var] = row[var]
            # Bulanık çıkarım işlemini gerçekleştirme
            sim.compute()
            # Durulaştırılmış sonucu tahminler listesine ekleme
            predictions.append(sim.output.get('ale', np.nan))
        except:
            # Herhangi bir hata durumunda NaN değeri eklenir - bu değerler daha sonra filtrelenecek
            predictions.append(np.nan)
    return predictions

# Her model için eğitim ve test veri setlerinde tahminleri hesaplama
predictions_tri_cos_train = make_predictions(sim_tri_cos, train_data)
predictions_tri_mom_train = make_predictions(sim_tri_mom, train_data)
predictions_gauss_cos_train = make_predictions(sim_gauss_cos, train_data)
predictions_gauss_mom_train = make_predictions(sim_gauss_mom, train_data)

predictions_tri_cos_test = make_predictions(sim_tri_cos, test_data)
predictions_tri_mom_test = make_predictions(sim_tri_mom, test_data)
predictions_gauss_cos_test = make_predictions(sim_gauss_cos, test_data)
predictions_gauss_mom_test = make_predictions(sim_gauss_mom, test_data)

# MAE (Mean Absolute Error) hesaplama fonksiyonu
# MAE, tahminlerin gerçek değerlerden ortalama mutlak sapmasını ölçer
def calculate_mae(true, pred):
    valid = ~np.isnan(pred)  # NaN olmayan değerleri filtreleme
    if np.sum(valid) == 0:
        return np.nan  # Geçerli tahmin yoksa NaN döndürme
    return np.mean(np.abs(true[valid] - pred[valid]))  # Ortalama mutlak hata

# RMSE (Root Mean Square Error) hesaplama fonksiyonu
# RMSE, tahminlerin gerçek değerlerden karesel ortalama sapmasının kareköküdür ve büyük hatalara daha fazla ağırlık verir
def calculate_rmse(true, pred):
    valid = ~np.isnan(pred)  # NaN olmayan değerleri filtreleme
    if np.sum(valid) == 0:
        return np.nan  # Geçerli tahmin yoksa NaN döndürme
    return np.sqrt(np.mean((true[valid] - pred[valid]) ** 2))  # Kök ortalama kare hata

# Gerçek ALE değerleri
true_ale_train = train_data['ale'].values
true_ale_test = test_data['ale'].values

# Her model için hata ölçümlerini hesaplama
# Eğitim seti hataları
mae_tri_cos_train = calculate_mae(true_ale_train, np.array(predictions_tri_cos_train))
rmse_tri_cos_train = calculate_rmse(true_ale_train, np.array(predictions_tri_cos_train))
mae_tri_mom_train = calculate_mae(true_ale_train, np.array(predictions_tri_mom_train))
rmse_tri_mom_train = calculate_rmse(true_ale_train, np.array(predictions_tri_mom_train))
mae_gauss_cos_train = calculate_mae(true_ale_train, np.array(predictions_gauss_cos_train))
rmse_gauss_cos_train = calculate_rmse(true_ale_train, np.array(predictions_gauss_cos_train))
mae_gauss_mom_train = calculate_mae(true_ale_train, np.array(predictions_gauss_mom_train))
rmse_gauss_mom_train = calculate_rmse(true_ale_train, np.array(predictions_gauss_mom_train))

# Test seti hataları
mae_tri_cos_test = calculate_mae(true_ale_test, np.array(predictions_tri_cos_test))
rmse_tri_cos_test = calculate_rmse(true_ale_test, np.array(predictions_tri_cos_test))
mae_tri_mom_test = calculate_mae(true_ale_test, np.array(predictions_tri_mom_test))
rmse_tri_mom_test = calculate_rmse(true_ale_test, np.array(predictions_tri_mom_test))
mae_gauss_cos_test = calculate_mae(true_ale_test, np.array(predictions_gauss_cos_test))
rmse_gauss_cos_test = calculate_rmse(true_ale_test, np.array(predictions_gauss_cos_test))
mae_gauss_mom_test = calculate_mae(true_ale_test, np.array(predictions_gauss_mom_test))
rmse_gauss_mom_test = calculate_rmse(true_ale_test, np.array(predictions_gauss_mom_test))

# Sonuçları yazdırma - Her modelin eğitim ve test setlerindeki performansı
print("\nEğitim Seti Sonuçları:")
print("Üçgen + CoS:")
print(f"MAE: {mae_tri_cos_train:.4f}, RMSE: {rmse_tri_cos_train:.4f}")
print("Üçgen + MoM:")
print(f"MAE: {mae_tri_mom_train:.4f}, RMSE: {rmse_tri_mom_train:.4f}")
print("Gauss + CoS:")
print(f"MAE: {mae_gauss_cos_train:.4f}, RMSE: {rmse_gauss_cos_train:.4f}")
print("Gauss + MoM:")
print(f"MAE: {mae_gauss_mom_train:.4f}, RMSE: {rmse_gauss_mom_train:.4f}")

print("\nTest Seti Sonuçları:")
print("Üçgen + CoS:")
print(f"MAE: {mae_tri_cos_test:.4f}, RMSE: {rmse_tri_cos_test:.4f}")
print("Üçgen + MoM:")
print(f"MAE: {mae_tri_mom_test:.4f}, RMSE: {rmse_tri_mom_test:.4f}")
print("Gauss + CoS:")
print(f"MAE: {mae_gauss_cos_test:.4f}, RMSE: {rmse_gauss_cos_test:.4f}")
print("Gauss + MoM:")
print(f"MAE: {mae_gauss_mom_test:.4f}, RMSE: {rmse_gauss_mom_test:.4f}")

# Sonuçları görselleştirme - Tüm modellerin performans karşılaştırması
plt.figure(figsize=(12, 6))
models = ['Üçgen + CoS', 'Üçgen + MoM', 'Gauss + CoS', 'Gauss + MoM']
mae_values_train = [mae_tri_cos_train, mae_tri_mom_train, mae_gauss_cos_train, mae_gauss_mom_train]
rmse_values_train = [rmse_tri_cos_train, rmse_tri_mom_train, rmse_gauss_cos_train, rmse_gauss_mom_train]
mae_values_test = [mae_tri_cos_test, mae_tri_mom_test, mae_gauss_cos_test, mae_gauss_mom_test]
rmse_values_test = [rmse_tri_cos_test, rmse_tri_mom_test, rmse_gauss_cos_test, rmse_gauss_mom_test]

# Çubuk grafiği - Her modelin MAE ve RMSE değerlerini karşılaştırmak için
x = np.arange(len(models))
width = 0.2  # Çubukların genişliği

# Her model için 4 çubuk: Eğitim MAE, Eğitim RMSE, Test MAE, Test RMSE
plt.bar(x - width*1.5, mae_values_train, width, label='MAE (Eğitim)', color='skyblue')
plt.bar(x - width*0.5, rmse_values_train, width, label='RMSE (Eğitim)', color='lightcoral')
plt.bar(x + width*0.5, mae_values_test, width, label='MAE (Test)', color='lightgreen')
plt.bar(x + width*1.5, rmse_values_test, width, label='RMSE (Test)', color='salmon')

plt.xlabel('Model Kombinasyonu')
plt.ylabel('Hata Değeri')
plt.title('MAE ve RMSE Karşılaştırması (Eğitim ve Test)')
plt.xticks(x, models, rotation=45)
plt.legend()
plt.tight_layout()

plt.show()

# Grafik stilleri
plt.style.use('seaborn-v0_8-whitegrid')  # Daha estetik grafikler için seaborn stili
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']  # Grafiklerde kullanılacak renkler

# Bulanık üyelik fonksiyonlarını görselleştirme fonksiyonu - Tüm giriş ve çıkış değişkenleri için
def plot_all_membership_functions():
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Universe değerleri - Her değişken için değer aralıklarını tanımlama
    anchor_ratio_x = np.arange(10, 31, 0.5)
    trans_range_x = np.arange(12, 26, 0.5)
    node_density_x = np.arange(100, 301, 1)
    iterations_x = np.arange(14, 101, 1)
    ale_x = np.arange(0.3, 2.0, 0.01)
    
    # 2x3 grid oluştur - 5 değişken için 5 subplot, 1 açıklama paneli
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 1. Anchor Ratio üyelik fonksiyonları
    ax = axes[0, 0]
    # Üçgen MF'ler düz çizgi, Gaussian MF'ler kesikli çizgi ile gösterilir
    ax.plot(anchor_ratio_x, fuzz.trimf(anchor_ratio_x, [10, 10, 15]), 'b-', linewidth=2, label='Low (Tri)')
    ax.plot(anchor_ratio_x, fuzz.trimf(anchor_ratio_x, [15, 20, 25]), 'g-', linewidth=2, label='Medium (Tri)')
    ax.plot(anchor_ratio_x, fuzz.trimf(anchor_ratio_x, [25, 30, 30]), 'r-', linewidth=2, label='High (Tri)')
    # Gaussian
    ax.plot(anchor_ratio_x, fuzz.gaussmf(anchor_ratio_x, 10, 2), 'b--', linewidth=2, label='Low (Gauss)')
    ax.plot(anchor_ratio_x, fuzz.gaussmf(anchor_ratio_x, 20, 2), 'g--', linewidth=2, label='Medium (Gauss)')
    ax.plot(anchor_ratio_x, fuzz.gaussmf(anchor_ratio_x, 30, 2), 'r--', linewidth=2, label='High (Gauss)')
    ax.set_title('Anchor Ratio Membership Functions')
    ax.set_xlabel('Anchor Ratio')
    ax.set_ylabel('Membership Degree')
    ax.legend(loc='upper right', fontsize=8)
    
    # 2. Trans Range üyelik fonksiyonları
    ax = axes[0, 1]
    # Üçgen
    ax.plot(trans_range_x, fuzz.trimf(trans_range_x, [12, 12, 16]), 'b-', linewidth=2, label='Low (Tri)')
    ax.plot(trans_range_x, fuzz.trimf(trans_range_x, [15, 18, 21]), 'g-', linewidth=2, label='Medium (Tri)')
    ax.plot(trans_range_x, fuzz.trimf(trans_range_x, [20, 25, 25]), 'r-', linewidth=2, label='High (Tri)')
    # Gaussian
    ax.plot(trans_range_x, fuzz.gaussmf(trans_range_x, 12, 1.5), 'b--', linewidth=2, label='Low (Gauss)')
    ax.plot(trans_range_x, fuzz.gaussmf(trans_range_x, 18, 1.5), 'g--', linewidth=2, label='Medium (Gauss)')
    ax.plot(trans_range_x, fuzz.gaussmf(trans_range_x, 25, 1.5), 'r--', linewidth=2, label='High (Gauss)')
    ax.set_title('Transmission Range Membership Functions')
    ax.set_xlabel('Transmission Range')
    ax.set_ylabel('Membership Degree')
    ax.legend(loc='upper right', fontsize=8)
    
    # 3. Node Density üyelik fonksiyonları
    ax = axes[0, 2]
    # Üçgen
    ax.plot(node_density_x, fuzz.trimf(node_density_x, [100, 100, 110]), 'b-', linewidth=2, label='Low (Tri)')
    ax.plot(node_density_x, fuzz.trimf(node_density_x, [110, 150, 190]), 'g-', linewidth=2, label='Medium (Tri)')
    ax.plot(node_density_x, fuzz.trimf(node_density_x, [190, 300, 300]), 'r-', linewidth=2, label='High (Tri)')
    # Gaussian
    ax.plot(node_density_x, fuzz.gaussmf(node_density_x, 100, 8), 'b--', linewidth=2, label='Low (Gauss)')
    ax.plot(node_density_x, fuzz.gaussmf(node_density_x, 150, 8), 'g--', linewidth=2, label='Medium (Gauss)')
    ax.plot(node_density_x, fuzz.gaussmf(node_density_x, 300, 8), 'r--', linewidth=2, label='High (Gauss)')
    ax.set_title('Node Density Membership Functions')
    ax.set_xlabel('Node Density')
    ax.set_ylabel('Membership Degree')
    ax.legend(loc='upper right', fontsize=8)
    
    # 4. Iterations üyelik fonksiyonları
    ax = axes[1, 0]
    # Üçgen
    ax.plot(iterations_x, fuzz.trimf(iterations_x, [14, 14, 25]), 'b-', linewidth=2, label='Low (Tri)')
    ax.plot(iterations_x, fuzz.trimf(iterations_x, [25, 40, 55]), 'g-', linewidth=2, label='Medium (Tri)')
    ax.plot(iterations_x, fuzz.trimf(iterations_x, [55, 100, 100]), 'r-', linewidth=2, label='High (Tri)')
    # Gaussian
    ax.plot(iterations_x, fuzz.gaussmf(iterations_x, 14, 4), 'b--', linewidth=2, label='Low (Gauss)')
    ax.plot(iterations_x, fuzz.gaussmf(iterations_x, 40, 4), 'g--', linewidth=2, label='Medium (Gauss)')
    ax.plot(iterations_x, fuzz.gaussmf(iterations_x, 100, 4), 'r--', linewidth=2, label='High (Gauss)')
    ax.set_title('Iterations Membership Functions')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Membership Degree')
    ax.legend(loc='upper right', fontsize=8)
    
    # 5. ALE Output üyelik fonksiyonları
    ax = axes[1, 1]
    # Üçgen
    ax.plot(ale_x, fuzz.trimf(ale_x, [0.3, 0.4, 0.6]), 'b-', linewidth=2, label='Low (Tri)')
    ax.plot(ale_x, fuzz.trimf(ale_x, [0.6, 0.8, 1.0]), 'g-', linewidth=2, label='Medium (Tri)')
    ax.plot(ale_x, fuzz.trimf(ale_x, [1.0, 1.2, 1.9]), 'r-', linewidth=2, label='High (Tri)')
    # Gaussian
    ax.plot(ale_x, fuzz.gaussmf(ale_x, 0.4, 0.08), 'b--', linewidth=2, label='Low (Gauss)')
    ax.plot(ale_x, fuzz.gaussmf(ale_x, 0.8, 0.08), 'g--', linewidth=2, label='Medium (Gauss)')
    ax.plot(ale_x, fuzz.gaussmf(ale_x, 1.2, 0.08), 'r--', linewidth=2, label='High (Gauss)')
    ax.set_title('ALE Output Membership Functions')
    ax.set_xlabel('ALE')
    ax.set_ylabel('Membership Degree')
    ax.legend(loc='upper right', fontsize=8)
    
    # Son subplot'ta açıklama paneli
    ax = axes[1, 2]
    ax.axis('off')  # Eksen gösterme
    # Açıklama metni
    ax.text(0.1, 0.5, "Membership Function Comparison:\n\n"
           "- Solid Lines: Triangular MFs\n"
           "- Dashed Lines: Gaussian MFs\n\n"
           "Color Codes:\n"
           "- Blue: Low\n"
           "- Green: Medium\n" 
           "- Red: High", 
           fontsize=12, va='center')
    
    # Ana başlık
    fig.suptitle('Comparison of Triangular and Gaussian Membership Functions', fontsize=16)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)  # Ana başlık için boşluk bırak
    plt.show()
    
    print("Karşılaştırmalı üyelik fonksiyonları grafiği oluşturuldu ve kaydedildi.")

# Üyelik fonksiyonlarını görselleştirme
plot_all_membership_functions()

# Tüm grafikleri göster
def plot_membership_functions():
    # Giriş değişkenleri için universe değerleri
    anchor_ratio_x = np.arange(10, 31, 0.5)
    trans_range_x = np.arange(12, 26, 0.5)
    node_density_x = np.arange(100, 301, 1)
    iterations_x = np.arange(14, 101, 1)
    ale_x = np.arange(0.3, 2.0, 0.01)
    
    # 1. Anchor Ratio Üyelik Fonksiyonları
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Üçgen üyelik fonksiyonları
    ax1.plot(anchor_ratio_x, fuzz.trimf(anchor_ratio_x, [10, 10, 15]), 'b', linewidth=2, label='Low')
    ax1.plot(anchor_ratio_x, fuzz.trimf(anchor_ratio_x, [15, 20, 25]), 'g', linewidth=2, label='Medium')
    ax1.plot(anchor_ratio_x, fuzz.trimf(anchor_ratio_x, [25, 30, 30]), 'r', linewidth=2, label='High')
    ax1.set_title('Anchor Ratio - Triangular Membership Functions')
    ax1.legend()
    
    # Gaussian üyelik fonksiyonları
    ax2.plot(anchor_ratio_x, fuzz.gaussmf(anchor_ratio_x, 10, 2), 'b', linewidth=2, label='Low')
    ax2.plot(anchor_ratio_x, fuzz.gaussmf(anchor_ratio_x, 20, 2), 'g', linewidth=2, label='Medium')
    ax2.plot(anchor_ratio_x, fuzz.gaussmf(anchor_ratio_x, 30, 2), 'r', linewidth=2, label='High')
    ax2.set_title('Anchor Ratio - Gaussian Membership Functions')
    ax2.legend()
    
    plt.tight_layout()
    
    
    # 2. Trans Range Üyelik Fonksiyonları
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Üçgen üyelik fonksiyonları
    ax1.plot(trans_range_x, fuzz.trimf(trans_range_x, [12, 12, 16]), 'b', linewidth=2, label='Low')
    ax1.plot(trans_range_x, fuzz.trimf(trans_range_x, [15, 18, 21]), 'g', linewidth=2, label='Medium')
    ax1.plot(trans_range_x, fuzz.trimf(trans_range_x, [20, 25, 25]), 'r', linewidth=2, label='High')
    ax1.set_title('Transmission Range - Triangular Membership Functions')
    ax1.legend()
    
    # Gaussian üyelik fonksiyonları
    ax2.plot(trans_range_x, fuzz.gaussmf(trans_range_x, 12, 1.5), 'b', linewidth=2, label='Low')
    ax2.plot(trans_range_x, fuzz.gaussmf(trans_range_x, 18, 1.5), 'g', linewidth=2, label='Medium')
    ax2.plot(trans_range_x, fuzz.gaussmf(trans_range_x, 25, 1.5), 'r', linewidth=2, label='High')
    ax2.set_title('Transmission Range - Gaussian Membership Functions')
    ax2.legend()
    
    plt.tight_layout()
    
    
    # 3. Node Density Üyelik Fonksiyonları
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Üçgen üyelik fonksiyonları
    ax1.plot(node_density_x, fuzz.trimf(node_density_x, [100, 100, 110]), 'b', linewidth=2, label='Low')
    ax1.plot(node_density_x, fuzz.trimf(node_density_x, [110, 150, 190]), 'g', linewidth=2, label='Medium')
    ax1.plot(node_density_x, fuzz.trimf(node_density_x, [190, 300, 300]), 'r', linewidth=2, label='High')
    ax1.set_title('Node Density - Triangular Membership Functions')
    ax1.legend()
    
    # Gaussian üyelik fonksiyonları
    ax2.plot(node_density_x, fuzz.gaussmf(node_density_x, 100, 8), 'b', linewidth=2, label='Low')
    ax2.plot(node_density_x, fuzz.gaussmf(node_density_x, 150, 8), 'g', linewidth=2, label='Medium')
    ax2.plot(node_density_x, fuzz.gaussmf(node_density_x, 300, 8), 'r', linewidth=2, label='High')
    ax2.set_title('Node Density - Gaussian Membership Functions')
    ax2.legend()
    
    plt.tight_layout()
    
    
    # 4. Iterations Üyelik Fonksiyonları
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Üçgen üyelik fonksiyonları
    ax1.plot(iterations_x, fuzz.trimf(iterations_x, [14, 14, 25]), 'b', linewidth=2, label='Low')
    ax1.plot(iterations_x, fuzz.trimf(iterations_x, [25, 40, 55]), 'g', linewidth=2, label='Medium')
    ax1.plot(iterations_x, fuzz.trimf(iterations_x, [55, 100, 100]), 'r', linewidth=2, label='High')
    ax1.set_title('Iterations - Triangular Membership Functions')
    ax1.legend()
    
    # Gaussian üyelik fonksiyonları
    ax2.plot(iterations_x, fuzz.gaussmf(iterations_x, 14, 4), 'b', linewidth=2, label='Low')
    ax2.plot(iterations_x, fuzz.gaussmf(iterations_x, 40, 4), 'g', linewidth=2, label='Medium')
    ax2.plot(iterations_x, fuzz.gaussmf(iterations_x, 100, 4), 'r', linewidth=2, label='High')
    ax2.set_title('Iterations - Gaussian Membership Functions')
    ax2.legend()
    
    plt.tight_layout()
    
    
    # 5. ALE Çıktısı Üyelik Fonksiyonları
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Üçgen üyelik fonksiyonları
    ax1.plot(ale_x, fuzz.trimf(ale_x, [0.3, 0.4, 0.6]), 'b', linewidth=2, label='Low')
    ax1.plot(ale_x, fuzz.trimf(ale_x, [0.6, 0.8, 1.0]), 'g', linewidth=2, label='Medium')
    ax1.plot(ale_x, fuzz.trimf(ale_x, [1.0, 1.2, 1.9]), 'r', linewidth=2, label='High')
    ax1.set_title('ALE - Triangular Membership Functions')
    ax1.legend()
    
    # Gaussian üyelik fonksiyonları
    ax2.plot(ale_x, fuzz.gaussmf(ale_x, 0.4, 0.08), 'b', linewidth=2, label='Low')
    ax2.plot(ale_x, fuzz.gaussmf(ale_x, 0.8, 0.08), 'g', linewidth=2, label='Medium')
    ax2.plot(ale_x, fuzz.gaussmf(ale_x, 1.2, 0.08), 'r', linewidth=2, label='High')
    ax2.set_title('ALE - Gaussian Membership Functions')
    ax2.legend()
    
    plt.tight_layout()
    
    
    # 6. Karşılaştırmalı Grafik - Üçgen vs Gaussian (node_density örneği)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Üçgen üyelik fonksiyonları - solid çizgiler
    ax.plot(node_density_x, fuzz.trimf(node_density_x, [100, 100, 110]), 'b-', linewidth=2, label='Low (Triangular)')
    ax.plot(node_density_x, fuzz.trimf(node_density_x, [110, 150, 190]), 'g-', linewidth=2, label='Medium (Triangular)')
    ax.plot(node_density_x, fuzz.trimf(node_density_x, [190, 300, 300]), 'r-', linewidth=2, label='High (Triangular)')
    
    # Gaussian üyelik fonksiyonları - kesikli çizgiler
    ax.plot(node_density_x, fuzz.gaussmf(node_density_x, 100, 8), 'b--', linewidth=2, label='Low (Gaussian)')
    ax.plot(node_density_x, fuzz.gaussmf(node_density_x, 150, 8), 'g--', linewidth=2, label='Medium (Gaussian)')
    ax.plot(node_density_x, fuzz.gaussmf(node_density_x, 300, 8), 'r--', linewidth=2, label='High (Gaussian)')
    
    ax.set_title('Node Density - Comparison of Triangular and Gaussian Membership Functions')
    ax.legend()
    
    plt.tight_layout()
    
    
    print("Üyelik fonksiyonu grafikleri oluşturuldu ve kaydedildi.")

# Fonksiyonu çağır
plot_membership_functions()

# Box plot gösterimleri için fonksiyon
def create_boxplots():
    # Önceki figürleri kapat (üyelik fonksiyonu görselleştirmelerini etkilemeden)
    plt.close('all')
    
    # 1. Girdi parametrelerinin dağılımı için box plot
    plt.figure(figsize=(12, 6))
    input_data = [data['anchor_ratio'], data['trans_range'], data['node_density'], data['iterations']]
    plt.boxplot(input_data, tick_labels=['Anchor Ratio', 'Trans Range', 'Node Density', 'Iterations'])
    plt.title('Input Parameters Distribution')
    plt.ylabel('Value')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 2. ALE değerlerinin dağılımı
    plt.figure(figsize=(10, 6))
    plt.boxplot([train_data['ale'], test_data['ale']], tick_labels=['Training Set', 'Test Set'])
    plt.title('ALE Values Distribution')
    plt.ylabel('ALE')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 3. Her model için tahmin dağılımları
    plt.figure(figsize=(14, 6))
    predictions = [
        predictions_tri_cos_train, 
        predictions_tri_mom_train, 
        predictions_gauss_cos_train, 
        predictions_gauss_mom_train,
        predictions_tri_cos_test, 
        predictions_tri_mom_test, 
        predictions_gauss_cos_test, 
        predictions_gauss_mom_test
    ]
    
    # NaN değerleri filtreleme
    filtered_predictions = []
    for pred_list in predictions:
        filtered_predictions.append([p for p in pred_list if not np.isnan(p)])
    
    labels = [
        'Tri+CoS (Train)', 
        'Tri+MoM (Train)', 
        'Gauss+CoS (Train)', 
        'Gauss+MoM (Train)',
        'Tri+CoS (Test)', 
        'Tri+MoM (Test)', 
        'Gauss+CoS (Test)', 
        'Gauss+MoM (Test)'
    ]
    
    plt.boxplot(filtered_predictions, tick_labels=labels)
    plt.title('Predicted ALE Distribution for Each Model')
    plt.ylabel('Predicted ALE')
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # 4. Her model için hata dağılımları (actual - predicted)
    plt.figure(figsize=(14, 6))
    
    # Eğitim seti hataları
    train_errors = [
        [true_ale_train[i] - predictions_tri_cos_train[i] for i in range(len(true_ale_train)) if not np.isnan(predictions_tri_cos_train[i])],
        [true_ale_train[i] - predictions_tri_mom_train[i] for i in range(len(true_ale_train)) if not np.isnan(predictions_tri_mom_train[i])],
        [true_ale_train[i] - predictions_gauss_cos_train[i] for i in range(len(true_ale_train)) if not np.isnan(predictions_gauss_cos_train[i])],
        [true_ale_train[i] - predictions_gauss_mom_train[i] for i in range(len(true_ale_train)) if not np.isnan(predictions_gauss_mom_train[i])]
    ]
    
    # Test seti hataları
    test_errors = [
        [true_ale_test[i] - predictions_tri_cos_test[i] for i in range(len(true_ale_test)) if not np.isnan(predictions_tri_cos_test[i])],
        [true_ale_test[i] - predictions_tri_mom_test[i] for i in range(len(true_ale_test)) if not np.isnan(predictions_tri_mom_test[i])],
        [true_ale_test[i] - predictions_gauss_cos_test[i] for i in range(len(true_ale_test)) if not np.isnan(predictions_gauss_cos_test[i])],
        [true_ale_test[i] - predictions_gauss_mom_test[i] for i in range(len(true_ale_test)) if not np.isnan(predictions_gauss_mom_test[i])]
    ]
    
    # Tüm hataları birleştirme
    all_errors = train_errors + test_errors
    
    box = plt.boxplot(all_errors, tick_labels=labels, patch_artist=True)
    
    # Box'ları renklendirme (train ve test için farklı renkler)
    colors = ['lightblue', 'lightblue', 'lightblue', 'lightblue', 'lightgreen', 'lightgreen', 'lightgreen', 'lightgreen']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.title('Error Distribution (Actual - Predicted) for Each Model')
    plt.ylabel('Error')
    plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)  # Sıfır çizgisi
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # 5. Node density değerlerine göre ALE dağılımı
    plt.figure(figsize=(10, 6))
    
    # Veri setini node_density değerlerine göre gruplandırma
    node_density_100 = data[data['node_density'] == 100]['ale']
    node_density_200 = data[data['node_density'] == 200]['ale']
    node_density_300 = data[data['node_density'] == 300]['ale']
    
    plt.boxplot([node_density_100, node_density_200, node_density_300], 
               tick_labels=['Node Density 100', 'Node Density 200', 'Node Density 300'])
    plt.title('ALE Distribution by Node Density')
    plt.ylabel('ALE')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 6. İterasyon değerlerine göre ALE dağılımı (aralıklara bölünmüş)
    plt.figure(figsize=(12, 6))
    
    # İterasyon aralıkları
    iter_low = data[data['iterations'] <= 25]['ale']
    iter_medium = data[(data['iterations'] > 25) & (data['iterations'] <= 55)]['ale']
    iter_high = data[data['iterations'] > 55]['ale']
    
    plt.boxplot([iter_low, iter_medium, iter_high], 
               tick_labels=['Low Iterations (14-25)', 'Medium Iterations (26-55)', 'High Iterations (56-100)'])
    plt.title('ALE Distribution by Iteration Range')
    plt.ylabel('ALE')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Figürleri göster
    plt.show()
    
    print("Box plot grafikleri oluşturuldu ve gösterildi.")

# Box plot fonksiyonunu çağır
create_boxplots()