# Video Kare Editörü — Logo / Nesne Temizleme Aracı

Videolardan logo, filigran, alt yazı bandı gibi istenmeyen öğeleri **kare kare**, kalite kaybı olmadan temizlemek için basit ve hızlı bir masaüstü araç. Klonlama Damgası (Clone Stamp) ve çok yöntemli bir Akıllı Doldurma (Content-Aware Fill) motoru bir arada.

> Bu araç kendi videolarınızdaki istenmeyen öğeleri (kendi logonuz, geçici bir bindirme, kayıt sırasında görünen bir zaman damgası vb.) temizlemek için tasarlanmıştır. Başkasına ait telif hakkıyla korunan içerikten filigran/imza kaldırmak için kullanılmamalıdır.

## Öne Çıkan Özellikler

- **Kayıpsız kare çıkarma:** Video, PNG formatında kare kare diske çıkarılır — hiçbir sıkıştırma kaybı olmadan düzenlenir.
- **Klonlama Damgası:** Photoshop'taki gibi `AltGr + Sol Tık` ile bir kaynak nokta seçip fırça ile başka bir yere "damgalarsınız". Fırçanın içinde damgalanacak görüntü canlı önizlenir.
- **Fırça şekilleri:** Daire, kare, üçgen, eşkenar dörtgen — istenirse döndürülebilir. Düz kenarlı logo/yazı bloklarını tam hizasında kapatmak için idealdir.
- **Shift ile "cetvel gibi" düz çizgi:** Fırçayla boyarken `Shift` tuşunu basılı tutup sürüklerseniz, darbe otomatik olarak yatay/dikey/45° bir çizgiye kilitlenir.
- **Akıllı Doldurma (çok yöntemli, otomatik seçim):** Silinecek alanı fırçayla işaretleyip "Uygula" dediğinizde, çevredeki içeriğe bakarak üç yöntem arasından en uygun olanı otomatik seçer:
  - **Yön-bazlı köprüleme** — ince bir bandın/çizginin/sınırın üzerine oturan alanlar için (satır/sütun bazında gerçek komşu piksellerden doldurur, en güvenilir sonuç).
  - **Shift-Map** — gerçekten dokulu/karmaşık arka planlar için (çim, kumaş, kalabalık) daha gerçekçi doku sentezi.
  - **Telea** — düz gradyan/gürültülü alanlarda her zaman tutarlı, yumuşak sonuç.

  Otomatik seçime güvenmezseniz, yöntemi elle "Telea" veya "Shift-Map" olarak sabitleyebilirsiniz.
- **Sabit konumlu logo için toplu işlem:** Logo videonun tamamında (ya da bir noktadan sonra) hep aynı yerdeyse, bölgeyi bir kez işaretleyip **"Bu Bölgeyi Tüm Karelere Uygula"** ile tüm kareleri tek seferde işletebilirsiniz. İşlem, mevcut CPU çekirdeklerine paylaştırılarak (çoklu-işlem) hızlandırılır ve video boyunca **aynı yöntem sabitlenerek** kare kare titreme/tutarsızlık önlenir.
- **Geri Al / Yinele:** Her fırça darbesi `Ctrl+Z` / `Ctrl+Y` ile geri alınabilir.
- **Kareyi orijinaline döndürme:** Diğer kareleri etkilemeden, istediğiniz kareyi tek başına ilk haline döndürebilirsiniz.
- **Proje kaydetme/açma:** Çalışmanızı bir proje dosyası olarak kaydedip daha sonra kaldığınız yerden devam edebilirsiniz.
- **Dışa aktarma:** Düzenlenmiş kareler + orijinal ses, kalite kaybı en aza indirilerek tek bir video dosyasında yeniden birleştirilir.

## Ekran Görüntüleri

*(Buraya kendi ekran görüntülerinizi ekleyin — örn. `docs/screenshot1.png` şeklinde bir görsel ekleyip aşağıdaki gibi referans verebilirsiniz.)*

```markdown
![Ana ekran](docs/screenshot1.png)
```

## Gereksinimler

- Python 3.9+
- [ffmpeg ve ffprobe](https://ffmpeg.org/) (PATH üzerinde erişilebilir olmalı)
- Python paketleri:
  - `PyQt5`
  - `opencv-contrib-python` ⚠️ **`opencv-python` değil** — Shift-Map (xphoto) sadece contrib pakette bulunur. Kurulu değilse program otomatik olarak Telea'ya döner, çökmez.
  - `numpy`

## Kurulum

```bash
git clone <bu-depo>
cd <depo-klasörü>
pip install PyQt5 opencv-contrib-python numpy
```

ffmpeg kurulu değilse:

```bash
# Windows (winget)
winget install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Linux (Debian/Ubuntu)
sudo apt install ffmpeg
```

## Kullanım

```bash
python frame_stamp_editor.py
# veya doğrudan bir video dosyasıyla:
python frame_stamp_editor.py video.mp4
```

Video açıldıktan sonra kareler arasında alttaki film şeridi ile gezinip Klonlama Damgası ya da Akıllı Doldurma araçlarıyla düzenleme yapabilirsiniz. Bitirince **Dosya > Dışa Aktar (Video Olarak)** ile sonucu tek bir video dosyası olarak kaydedin.

## Kısayollar

| Tuş / Fare | İşlev |
|---|---|
| `AltGr` + Sol Tık | Klonlama kaynağını seç |
| `Shift` + sürükle | Fırçayı düz çizgiye (yatay/dikey/45°) kilitle |
| Sağ `Ctrl` | Akıllı Doldurma'yı uygula |
| `Ctrl+Z` / `Ctrl+Y` | Geri al / Yinele |
| `←` / `→` | Önceki / sonraki kare |
| `[` / `]` | Fırça boyutunu küçült / büyüt |
| `Shift+S` | Fırça şeklini değiştir |
| `P` | Önizlemeyi aç/kapat |
| Orta fare tuşu + sürükle | Görünümü kaydır (pan) |
| Fare tekerleği | Yakınlaştır / uzaklaştır |
| `Ctrl+O` | Video aç |
| `Ctrl+Shift+O` | Proje aç |
| `Ctrl+S` / `Ctrl+Shift+S` | Projeyi kaydet / farklı kaydet |
| `Ctrl+E` | Dışa aktar |

## .exe Olarak Paketleme (Windows)

Uygulamayı PyInstaller ile tek bir Windows uygulamasına dönüştürebilirsiniz:

```bash
pip install pyinstaller
python -m PyInstaller --noconfirm --onedir --windowed --name FrameStampEditor frame_stamp_editor.py
```

Sonuç `dist\FrameStampEditor\` klasöründe oluşur — **klasörün tamamını** (sadece `.exe` dosyasını değil) taşımanız gerekir.

> **Not:** `pyinstaller` komutu "tanınmıyor" hatası verirse, PATH sorunundan kaynaklanır; `python -m PyInstaller ...` şeklinde çalıştırmak genelde çözer.

**Bilinmesi gerekenler:**
- ffmpeg pakete otomatik dahil edilmez; hedef bilgisayarda ayrıca kurulu olmalı (ya da `--add-binary` ile pakete gömülebilir).
- İmzasız `.exe` dosyaları Windows Defender/antivirüs tarafından yanlışlıkla şüpheli işaretlenebilir — bilinen ve zararsız bir durumdur.
- Derlemeyi yaptığınız bilgisayarda çalışması, başka bir bilgisayarda da çalışacağı anlamına gelmez; paylaşmadan önce farklı bir Windows makinede test edin.

## Proje Dosyası Formatı

Projeler, kaynak video yolu ve kare klasörüne referans veren bir JSON manifest dosyası olarak kaydedilir; düzenlenmiş kareler ayrı bir klasörde PNG olarak tutulur.

## Bilinen Sınırlamalar

- Akıllı Doldurma'nın otomatik yöntem seçimi, çok alışılmadık/karma sahnelerde (ör. hem ince bir bant hem yoğun doku aynı anda) ideal olmayan bir seçim yapabilir — böyle durumlarda yöntemi elle "Telea" ya da "Shift-Map" olarak sabitleyin.
- "Tüm Karelere Uygula" toplu işlemi her kareyi doğrudan diske yazar; tek tek `Ctrl+Z` ile geri alınamaz (gerekirse ilgili kareyi "Orijinale Döndür" ile eski haline getirebilirsiniz).
- Shift-Map (xphoto) yalnızca `opencv-contrib-python` kuruluysa kullanılabilir.

## Lisans

*(Depoya uygun bir lisans dosyası ekleyin — örn. MIT, GPL-3.0 vb.)*
