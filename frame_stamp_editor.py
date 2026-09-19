# -*- coding: utf-8 -*-
"""
Video Kare Editörü - Logo/Nesne Temizleme Aracı
=================================================
Basit ve hızlı, kare-kare video düzeltme aracı.

Ne yapar?
---------
  - Bir video dosyasını sürükle-bırak (ya da Dosya > Aç) ile yükler.
  - Videoyu KALİTE KAYBI OLMADAN (PNG, lossless) kare kare diske çıkarır.
  - Kareler arasında bir "film şeridi" (slider) ile gezinirsin.
  - Klonlama Damgası (Clone Stamp): Photoshop'taki gibi, AltGr+Sol tık ile
    bir kaynak nokta seçip, fırça ile o bölgeyi başka bir yere "damgalarsın".
    Logo / yazı gibi şeyleri, arkasındaki dokuyu elle taşıyarak temizlemek
    için idealdir. Kaynak seçtikten sonra, fırçanın içinde damgalanacak
    görüntü canlı olarak önizlenir (Photoshop'taki gibi) - böylece
    boyamadan önce hizalamayı görebilirsin.
  - Fırça ucu daire, kare, üçgen veya eşkenar dörtgen olabilir ve
    istenirse döndürülebilir; düz kenarlı logo/yazı bloklarında işi
    kolaylaştırır.
  - Akıllı Doldurma (Content-Aware Fill): fırça ile silmek istediğin alanı
    kırmızı ile boyarsın, "Uygula" dersin; OpenCV'nin inpaint algoritması
    o bölgeyi çevresindeki dokuya bakarak otomatik doldurur (Krita'daki
    "resynthesize" aracına benzer, basitleştirilmiş sürüm).
  - Her fırça darbesi geri alınabilir (Ctrl+Z / Ctrl+Y).
  - İstediğin an o kareyi orijinal haline döndürebilirsin (diğer kareleri
    etkilemeden).
  - Bitirince "Dışa Aktar" ile düzenlenmiş kareler + orijinal ses tekrar
    tek bir video dosyası olarak (yine kalite kaybı en aza indirilerek)
    birleştirilir.

Gereksinimler:
    pip install PyQt5 opencv-contrib-python numpy
    (Not: "Akıllı Doldurma" artık mümkünse OpenCV'nin xphoto/Shift-Map
    algoritmasını kullanıyor - bu modül sadece opencv-contrib-python
    paketinde var, sade opencv-python'da yok. Kurulu değilse program
    otomatik olarak eski Telea yöntemine geri döner, çökmez.)
    Sistemde ffmpeg ve ffprobe kurulu ve PATH'te olmalı.

Çalıştırma:
    python frame_stamp_editor.py
    (veya bir video dosyasını doğrudan argüman olarak verebilirsin)
"""

import os
import sys
import glob
import shutil
import subprocess
import tempfile
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import cv2

# "Akıllı Doldurma" için tercih edilen yöntem: OpenCV'nin xphoto modülündeki
# Shift-Map (patch-tabanlı) inpaint algoritması. Klasik cv2.inpaint (Telea)
# sadece kenarlardaki rengi içe doğru yayarken, Shift-Map görüntü içinde
# benzer DOKU PARÇALARI arayıp kopyalar; bu yüzden karmaşık/dokulu arka
# planlarda (çim, tuğla, kumaş, desenli yüzeyler...) çok daha gerçekçi
# sonuçlar verir. xphoto modülü sadece "opencv-contrib-python" paketinde
# bulunur; sade "opencv-python" kuruluysa bu import başarısız olur ve
# program otomatik olarak eski Telea yöntemine geri döner (çökmez).
try:
    _ = cv2.xphoto.INPAINT_SHIFTMAP  # modülün gerçekten var olduğunu doğrula
    HAVE_XPHOTO = True
except AttributeError:
    HAVE_XPHOTO = False

from PyQt5.QtCore import Qt, QPoint, QPointF, QRectF, QSize, pyqtSignal, QThread, QEvent
from PyQt5.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QIcon, QKeySequence, QPalette,
)
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QSlider, QSpinBox, QFileDialog, QMessageBox, QProgressDialog,
    QToolBar, QAction, QShortcut, QRadioButton, QButtonGroup, QGroupBox,
    QStyle, QSizePolicy, QFrame, QComboBox, QCheckBox,
)


# --------------------------------------------------------------------------- #
#  ffmpeg / ffprobe yardımcıları
# --------------------------------------------------------------------------- #
def _binary_path(name: str) -> str:
    """ffmpeg/ffprobe'u sırayla şurada arar:
    1) PyInstaller --onefile paketlerinde açılan geçici klasör (sys._MEIPASS)
    2) PyInstaller --onedir paketlerinde çalıştırılabilir dosyanın yanı
    3) Normal .py olarak çalıştırılıyorsa betiğin bulunduğu klasör
    4) Hiçbiri yoksa sistem PATH'i (subprocess bunu kendisi çözer)
    Bu sayede ffmpeg.exe/ffprobe.exe'yi uygulamayla birlikte paketleyip
    (bkz. build.spec) dağıtabilirsiniz; PATH'te ffmpeg olması şart değildir."""
    exe_name = name + (".exe" if os.name == "nt" else "")
    search_dirs = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            search_dirs.append(meipass)
        search_dirs.append(os.path.dirname(sys.executable))
    else:
        search_dirs.append(os.path.dirname(os.path.abspath(__file__)))

    for d in search_dirs:
        candidate = os.path.join(d, exe_name)
        if os.path.isfile(candidate):
            return candidate
    return name  # PATH üzerinden çözülsün


FFMPEG = _binary_path("ffmpeg")
FFPROBE = _binary_path("ffprobe")
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def check_ffmpeg() -> bool:
    try:
        subprocess.run([FFMPEG, "-version"], capture_output=True, check=True,
                        creationflags=NO_WINDOW)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def probe_video(path: str) -> dict:
    """Video hakkında fps, kare sayısı, çözünürlük ve ses olup olmadığı
    bilgisini döndürür."""
    info = {"fps": 25.0, "width": 0, "height": 0, "has_audio": False, "nb_frames": None}
    try:
        out = subprocess.run(
            [FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=NO_WINDOW, timeout=20,
        ).stdout
        data = json.loads(out)
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video" and info["width"] == 0:
                info["width"] = int(stream.get("width", 0))
                info["height"] = int(stream.get("height", 0))
                rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "25/1"
                num, _, den = rate.partition("/")
                try:
                    num = float(num)
                    den = float(den) if den else 1.0
                    if den > 0:
                        info["fps"] = num / den
                except ValueError:
                    pass
                nb = stream.get("nb_frames")
                if nb and nb.isdigit():
                    info["nb_frames"] = int(nb)
            elif stream.get("codec_type") == "audio":
                info["has_audio"] = True
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------- #
#  Kare çıkarma / video birleştirme işçileri (QThread - arayüzü kilitlemesin)
# --------------------------------------------------------------------------- #
class ExtractWorker(QThread):
    progress = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)   # {"frame_count":.., "fps":.., "has_audio":..}
    finished_err = pyqtSignal(str)

    def __init__(self, video_path, work_dir):
        super().__init__()
        self.video_path = video_path
        self.work_dir = work_dir

    def run(self):
        try:
            orig_dir = os.path.join(self.work_dir, "orig")
            edit_dir = os.path.join(self.work_dir, "edit")
            os.makedirs(orig_dir, exist_ok=True)
            os.makedirs(edit_dir, exist_ok=True)

            info = probe_video(self.video_path)

            self.progress.emit("Kareler çıkartılıyor (kalite kaybı olmadan, PNG)...")
            # PNG lossless'tır. Kaynak kareleri olduğu gibi (kopyalamadan/atlamadan)
            # sıraya koymak için: yeni ffmpeg sürümlerinde "-fps_mode passthrough",
            # eski sürümlerde ise (kaldırılan) "-vsync 0" kullanılır. Sürümü önceden
            # bilemediğimiz için sırayla deniyoruz; hiçbiri desteklenmiyorsa hiç
            # bayrak vermeden (ffmpeg'in varsayılanıyla) devam ediyoruz.
            out_pattern = os.path.join(orig_dir, "%06d.png")
            attempts = [
                [FFMPEG, "-y", "-i", self.video_path, "-fps_mode", "passthrough", out_pattern],
                [FFMPEG, "-y", "-i", self.video_path, "-vsync", "0", out_pattern],
                [FFMPEG, "-y", "-i", self.video_path, out_pattern],
            ]
            res = None
            for cmd in attempts:
                res = subprocess.run(cmd, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
                if res.returncode == 0:
                    break
                if "Unrecognized option" not in (res.stderr or "") and "Option not found" not in (res.stderr or ""):
                    break  # başka türden bir hata; bayrak sorunu değil, tekrar denemenin anlamı yok
            if res is None or res.returncode != 0:
                self.finished_err.emit("Kareler çıkartılamadı:\n" + (res.stderr or "")[-1500:])
                return

            frame_files = sorted(glob.glob(os.path.join(orig_dir, "*.png")))
            if not frame_files:
                self.finished_err.emit("Videodan hiç kare çıkartılamadı.")
                return

            # Düzenlenebilir kopya: başlangıçta orijinalle birebir aynı.
            self.progress.emit("Düzenleme kopyası hazırlanıyor...")
            for f in frame_files:
                shutil.copy2(f, os.path.join(edit_dir, os.path.basename(f)))

            audio_path = None
            if info["has_audio"]:
                self.progress.emit("Ses ayrıştırılıyor...")
                audio_path = os.path.join(self.work_dir, "audio.mka")
                acmd = [FFMPEG, "-y", "-i", self.video_path, "-vn",
                        "-c:a", "copy", audio_path]
                ares = subprocess.run(acmd, capture_output=True, creationflags=NO_WINDOW)
                if ares.returncode != 0 or not os.path.isfile(audio_path):
                    # copy başarısız olduysa (nadir bir codec), aac'ye çevirerek dene
                    acmd2 = [FFMPEG, "-y", "-i", self.video_path, "-vn",
                             "-c:a", "aac", "-b:a", "192k", audio_path]
                    ares2 = subprocess.run(acmd2, capture_output=True, creationflags=NO_WINDOW)
                    if ares2.returncode != 0:
                        audio_path = None

            self.finished_ok.emit({
                "frame_count": len(frame_files),
                "fps": info["fps"],
                "width": info["width"],
                "height": info["height"],
                "audio_path": audio_path,
                "orig_dir": orig_dir,
                "edit_dir": edit_dir,
            })
        except Exception as e:
            self.finished_err.emit(str(e))


class ExportWorker(QThread):
    finished_ok = pyqtSignal(str)
    finished_err = pyqtSignal(str)

    def __init__(self, edit_dir, fps, audio_path, output_path, lossless=True):
        super().__init__()
        self.edit_dir = edit_dir
        self.fps = fps
        self.audio_path = audio_path
        self.output_path = output_path
        self.lossless = lossless

    def run(self):
        try:
            pattern = os.path.join(self.edit_dir, "%06d.png")
            cmd = [FFMPEG, "-y", "-framerate", str(self.fps), "-i", pattern]
            if self.audio_path and os.path.isfile(self.audio_path):
                cmd += ["-i", self.audio_path]
            if self.lossless:
                cmd += ["-c:v", "libx264", "-crf", "0", "-preset", "slow"]
            else:
                cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "slow"]
            cmd += ["-pix_fmt", "yuv420p"]
            if self.audio_path and os.path.isfile(self.audio_path):
                cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
            cmd += [self.output_path]

            res = subprocess.run(cmd, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
            if res.returncode != 0:
                self.finished_err.emit("Dışa aktarma başarısız:\n" + res.stderr[-1500:])
                return
            self.finished_ok.emit(self.output_path)
        except Exception as e:
            self.finished_err.emit(str(e))


# --------------------------------------------------------------------------- #
#  Fırça maskesi (yumuşak / feathered kenarlı daire) - klonlama ve akıllı
#  doldurma fırçası bu maskeyi kullanır ki kenarlar sert görünmesin.
# --------------------------------------------------------------------------- #
class BrushShape:
    """Kullanılabilir fırça uçları."""
    CIRCLE = "circle"
    SQUARE = "square"
    TRIANGLE = "triangle"
    DIAMOND = "diamond"


BRUSH_SHAPE_LABELS = [
    ("Daire", BrushShape.CIRCLE),
    ("Kare", BrushShape.SQUARE),
    ("Üçgen", BrushShape.TRIANGLE),
    ("Eşkenar Dörtgen", BrushShape.DIAMOND),
]


def brush_shape_metric(radius: int, shape: str = BrushShape.CIRCLE,
                       angle: float = 0.0) -> np.ndarray:
    """Fırça şekli için "yarıçap benzeri" bir mesafe haritası üretir.

    Döndürülen dizide değer, şeklin TAM KENARINDA `radius`, merkezinde 0'dır
    ve arada doğrusal büyür. Böylece şekil ne olursa olsun (daire, kare,
    üçgen, eşkenar dörtgen) aynı yumuşatma (feather) formülünü
    kullanabiliyoruz: sadece "mesafe"nin tanımı değişiyor.

    angle: şekli saat yönünde döndürür (derece). Daire için etkisizdir."""
    radius = max(1, int(radius))
    size = radius * 2 + 1
    yy, xx = np.mgrid[0:size, 0:size]
    dx = (xx - radius).astype(np.float32)
    dy = (yy - radius).astype(np.float32)

    if angle and shape != BrushShape.CIRCLE:
        a = np.deg2rad(float(angle))
        ca, sa = np.cos(a), np.sin(a)
        dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca

    if shape == BrushShape.SQUARE:
        # Chebyshev mesafesi -> kare. Kare, yarıçapı `radius` olan çemberin
        # İÇİNE yerleştiriliyor (yarım köşegen = radius, yarım kenar =
        # radius/√2). Aksi halde fırça döndürüldüğünde köşeler çekirdek
        # dizisinin dışına taşıp kırpılırdı.
        d = np.maximum(np.abs(dx), np.abs(dy)) * np.float32(np.sqrt(2.0))
    elif shape == BrushShape.DIAMOND:
        # Manhattan mesafesi -> köşegenleri eksenlere paralel eşkenar dörtgen
        d = np.abs(dx) + np.abs(dy)
    elif shape == BrushShape.TRIANGLE:
        # Tepe noktası yukarı bakan eşkenar üçgen. Üçgen, merkezden geçen
        # 3 yarı-düzlemin kesişimidir; her kenarın normaline izdüşümün en
        # büyüğü bize "kenara ne kadar yakınız" bilgisini verir. İç yarıçap
        # (radius/2) ile normalize edip radius ölçeğine taşıyoruz.
        px, py = dx, -dy  # görüntüde y aşağı artar; matematiksel eksene çevir
        d = None
        for edge_angle in (270.0, 30.0, 150.0):
            t = np.deg2rad(edge_angle)
            proj = px * np.cos(t) + py * np.sin(t)
            d = proj if d is None else np.maximum(d, proj)
        d = np.maximum(d * 2.0, 0.0)
    else:
        d = np.sqrt(dx * dx + dy * dy)
    return d.astype(np.float32)


def make_shape_mask(radius: int, shape: str = BrushShape.CIRCLE,
                    angle: float = 0.0) -> np.ndarray:
    """Fırça şeklinin SERT (0/1) maskesi. Akıllı Doldurma maskesini
    işaretlerken kullanılır; inpaint maskesi ikili olmak zorunda olduğu için
    burada yumuşatma uygulanmaz."""
    return brush_shape_metric(radius, shape, angle) <= max(1, int(radius))


def make_brush_kernel(radius: int, softness: float = 35.0,
                      shape: str = BrushShape.CIRCLE,
                      angle: float = 0.0) -> np.ndarray:
    """radius yarıçaplı, merkezi 1.0 kenara doğru 0.0'a yumuşayan (feather)
    bir alfa maskesi (float32, HxW, tek kanal) üretir.

    shape: daire / kare / üçgen / eşkenar dörtgen.
    softness: 0 (sert kenar) - 100 (çok yumuşak/geniş geçiş) arası. Kullanıcı
    arayüzdeki "Kenar Yumuşatma" kaydırıcısıyla ayarlar."""
    radius = max(1, int(radius))
    dist = brush_shape_metric(radius, shape, angle)

    softness = float(np.clip(softness, 0, 100)) / 100.0
    # softness=0  -> inner ~= radius   (neredeyse hiç geçiş yok, sert kenar)
    # softness=100 -> inner ~= radius*0.1 (merkezde küçük bir katı çekirdek,
    #                 geri kalanı geniş ve yumuşak bir geçiş)
    inner = max(radius * (1.0 - softness * 0.9), 0.5)

    t = np.clip((radius - dist) / max(radius - inner, 1e-6), 0, 1)
    smooth = t * t * (3 - 2 * t)  # smoothstep - lineerden daha doğal bir geçiş
    alpha = np.where(dist <= inner, 1.0, smooth).astype(np.float32)
    alpha = np.where(dist > radius, 0.0, alpha)
    return alpha


# Fırça her fare hareketinde yeniden üretilmesin diye küçük bir önbellek.
# (Fırça boyutu/yumuşaklığı/şekli sık değişmez; aynı parametrelerle gelen
#  çağrılarda hazır diziyi döndürüyoruz.)
_kernel_cache = {}
_mask_cache = {}


def cached_brush_kernel(radius, softness, shape, angle):
    key = (int(radius), round(float(softness), 1), shape, round(float(angle), 1))
    k = _kernel_cache.get(key)
    if k is None:
        k = make_brush_kernel(*key)
        if len(_kernel_cache) > 32:
            _kernel_cache.clear()
        _kernel_cache[key] = k
    return k


def cached_shape_mask(radius, shape, angle):
    key = (int(radius), shape, round(float(angle), 1))
    m = _mask_cache.get(key)
    if m is None:
        m = make_shape_mask(*key)
        if len(_mask_cache) > 32:
            _mask_cache.clear()
        _mask_cache[key] = m
    return m


def is_altgr(modifiers) -> bool:
    """Sağ Alt (AltGr) tuşunun basılı olup olmadığını platformdan bağımsız
    şekilde tespit etmeye çalışır. X11/Linux'ta Qt.GroupSwitchModifier
    olarak; Windows'ta ise AltGr genellikle Ctrl+Alt kombinasyonu olarak
    iletilir - bu yüzden ikisini de kontrol ediyoruz."""
    if modifiers & Qt.GroupSwitchModifier:
        return True
    if (modifiers & Qt.ControlModifier) and (modifiers & Qt.AltModifier):
        return True
    return False


def is_right_ctrl(event) -> bool:
    """Basılan tuşun SOL değil SAĞ Ctrl olduğunu, ham donanım tarama koduna
    (native scan code) bakarak tespit etmeye çalışır. Qt, sol/sağ Ctrl'yi
    modifiers() üzerinden ayırt etmez; bu yüzden platforma özgü scan code
    bilgisine bakmak gerekiyor:
      - Windows: sağ Ctrl'nin tarama kodu genişletilmiş (0xE0) önekle gelir,
        bu da Qt'de 0xFF'in üzerinde bir değer olarak görünür.
      - Linux (X11/evdev): sağ Ctrl için neredeyse tüm klavye düzenlerinde
        sabit olan tarama kodu 105'tir (fiziksel tuş konumuna dayanır).
      - macOS/diğer: güvenilir bir ayrım yapamıyoruz; yanlış-negatif
        vermemek için her iki Ctrl'yi de kabul ediyoruz.
    """
    try:
        scan = event.nativeScanCode()
    except Exception:
        return True
    if sys.platform == "win32":
        return scan > 0xFF
    if sys.platform.startswith("linux"):
        return scan == 105
    return True


class Tool:
    CLONE = "clone"
    HEAL = "heal"


def _detect_band_axis(bgr: np.ndarray, mask_for_inpaint: np.ndarray, strip: int = 12,
                       threshold: float = 70.0):
    """Maskenin KARŞIT kenarlarındaki (üst/alt, sol/sağ) ince şeritlerin
    ortalama rengine bakar. Maske, siyah bir bant/çerçeve kenarı ya da ince
    tek renkli bir bandın (örn. beyaz çizgi) ÜZERİNDEYSE, bu şeritlerin
    ortalamaları arasında ÇOK BÜYÜK bir fark olur. Sadece dokulu (çim,
    kumaş...) ya da yumuşak gradyanlı (gökyüzü) alanlarda bu fark küçük kalır.

    Fark büyükse, HANGİ yönde olduğunu da döndürür:
      - üst/alt farkı baskınsa  -> 'h' (yapı YATAY; satır-bazlı köprüleme gerekir)
      - sol/sağ farkı baskınsa  -> 'v' (yapı DİKEY; sütun-bazlı köprüleme gerekir)
      - ikisi de eşiğin altındaysa -> None (net bir bant/sınır yok)

    Ölçülen değerler (test görüntüleriyle):
      - Gerçek bir sınırın/bandın üzerindeki maske:  ~200
      - En zorlu durum: sert gökyüzü/gün batımı:      ~48
      - Saf/yapısız doku (sınır yok):                 ~3-5
    Aradaki büyük boşluk sayesinde threshold=70 güvenli bir ayrım noktası.
    """
    ys, xs = np.where(mask_for_inpaint > 0)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = bgr.shape[:2]

    def strip_mean(sy0, sy1, sx0, sx1):
        sy0, sy1 = max(0, sy0), min(h, sy1)
        sx0, sx1 = max(0, sx0), min(w, sx1)
        if sy1 <= sy0 or sx1 <= sx0:
            return None
        return bgr[sy0:sy1, sx0:sx1].reshape(-1, 3).mean(axis=0)

    top = strip_mean(y0 - strip, y0, x0, x1 + 1)
    bottom = strip_mean(y1 + 1, y1 + 1 + strip, x0, x1 + 1)
    left = strip_mean(y0, y1 + 1, x0 - strip, x0)
    right = strip_mean(y0, y1 + 1, x1 + 1, x1 + 1 + strip)

    vdiff = float(np.linalg.norm(top - bottom)) if (top is not None and bottom is not None) else 0.0
    hdiff = float(np.linalg.norm(left - right)) if (left is not None and right is not None) else 0.0

    if vdiff < threshold and hdiff < threshold:
        return None
    # üst/alt (vdiff) farklıysa yapı YATAY -> satır-bazlı ('h') doldurma;
    # sol/sağ (hdiff) farklıysa yapı DİKEY -> sütun-bazlı ('v') doldurma.
    return 'h' if vdiff >= hdiff else 'v'


def _directional_fill(bgr: np.ndarray, mask_for_inpaint: np.ndarray, axis: str) -> np.ndarray:
    """Maskeyi, EKSEN YÖNÜNDEKİ gerçek komşu piksel değerleri arasında
    doğrusal enterpolasyonla doldurur:
      - axis='h': her SATIR için, o satırda maskenin hemen SOLUNDAKİ ve
        SAĞINDAKİ gerçek piksel renkleri arasında enterpolasyon yapar.
        Yatay bir bandın/çizginin/sınırın üzerine oturan bir maske için
        idealdir (her satır zaten kendi içinde tek renk olduğundan).
      - axis='v': aynı mantık, sütun bazında (üst/alt komşular) - dikey
        bir bant/sınır için idealdir.

    Bu yöntem, Telea'nın (2D yayılma tabanlı) GENİŞ bir maskeyi İNCE bir
    bandın üzerinde köprüleyememe sorununu (bandın iki tarafındaki farklı
    renklerin ortada birleşip bandı "sıkıştırması") tamamen çözer - çünkü
    her satır/sütun sadece KENDİ gerçek komşularından dolduruluyor, genel
    bir 2D algoritmaya güvenilmiyor.
    """
    out = bgr.astype(np.float32).copy()
    h, w = bgr.shape[:2]
    ys, xs = np.where(mask_for_inpaint > 0)
    if ys.size == 0:
        return bgr

    if axis == 'h':
        y0, y1 = int(ys.min()), int(ys.max())
        for y in range(y0, y1 + 1):
            row = mask_for_inpaint[y] > 0
            if not row.any():
                continue
            xs_row = np.where(row)[0]
            lx, rx = int(xs_row.min()), int(xs_row.max())
            left_x = lx - 1 if lx - 1 >= 0 else rx + 1
            right_x = rx + 1 if rx + 1 < w else lx - 1
            left_x = max(0, min(w - 1, left_x))
            right_x = max(0, min(w - 1, right_x))
            left_c, right_c = out[y, left_x], out[y, right_x]
            n = rx - lx + 1
            if n > 1:
                t = (np.arange(n, dtype=np.float32) / (n - 1))[:, None]
            else:
                t = np.array([[0.5]], dtype=np.float32)
            out[y, lx:rx + 1] = left_c[None, :] * (1 - t) + right_c[None, :] * t
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        for x in range(x0, x1 + 1):
            col = mask_for_inpaint[:, x] > 0
            if not col.any():
                continue
            ys_col = np.where(col)[0]
            ty, by = int(ys_col.min()), int(ys_col.max())
            top_y = ty - 1 if ty - 1 >= 0 else by + 1
            bot_y = by + 1 if by + 1 < h else ty - 1
            top_y = max(0, min(h - 1, top_y))
            bot_y = max(0, min(h - 1, bot_y))
            top_c, bot_c = out[top_y, x], out[bot_y, x]
            n = by - ty + 1
            if n > 1:
                t = (np.arange(n, dtype=np.float32) / (n - 1))[:, None]
            else:
                t = np.array([[0.5]], dtype=np.float32)
            out[ty:by + 1, x] = top_c[None, :] * (1 - t) + bot_c[None, :] * t

    return np.clip(out, 0, 255).astype(np.uint8)


def _local_texture_score(bgr: np.ndarray, mask_for_inpaint: np.ndarray, ring_px: int = 20) -> float:
    """Doldurulacak alanın HEMEN ÇEVRESİNDEKİ dokunun ne kadar "karmaşık"
    olduğunu ölçer (Laplacian varyansı - klasik bir bulanıklık/doku metriği).
    Düz gökyüzü/deniz gibi pürüzsüz gradyanlarda çok düşük, çim/tuğla/desenli
    yüzey gibi dokulu alanlarda yüksek çıkar. Bu skora göre hangi inpaint
    algoritmasının kullanılacağına karar veriyoruz (bkz. inpaint_rgb).

    NOT: Gerçek video karelerinde her zaman biraz sensör gürültüsü ve
    sıkıştırma (H.264 vb.) artefaktı bulunur; bu, aslında "düz" olan bir
    yüzeyde bile Laplacian varyansını yapay olarak yükseltip algoritmanın
    yanlışlıkla Shift-Map'i seçmesine (ve karede karede farklı, tutarsız
    sonuçlara) yol açabilir. Bunu azaltmak için varyansı ölçmeden önce
    hafif bir gürültü temizleme (median blur) uyguluyoruz - gerçek doku
    hâlâ ayırt edilebiliyor ama piksel gürültüsü/blok artefaktları
    skoru şişirmiyor.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    outer = cv2.dilate(mask_for_inpaint, np.ones((ring_px, ring_px), np.uint8))
    ring = cv2.bitwise_and(outer, cv2.bitwise_not(mask_for_inpaint))
    if not ring.any():
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = lap[ring > 0]
    return float(vals.var()) if vals.size else 0.0


# Bu eşiğin altındaki alanlar "düz/pürüzsüz" (gökyüzü, deniz, duvar...)
# sayılır ve klasik Telea ile; üstündekiler "dokulu/karmaşık" (çim, tuğla,
# desenli kumaş, kalabalık arka plan...) sayılır ve Shift-Map ile doldurulur.
# Gerçek video gürültüsü payı için eski sentetik-görüntü eşiğinden (8.0)
# daha temkinli/yüksek tutuluyor - şüpheli durumda Telea'ya kayıyoruz,
# çünkü Telea'nın "yanlış" sonucu en kötü ihtimalle hafif bulanık, Shift-
# Map'inki ise tutarsız bir "yama" olabiliyor.
_TEXTURE_THRESHOLD = 18.0


def _mask_roi_bounds(rgb_array: np.ndarray, mask_for_inpaint: np.ndarray):
    """Maskenin bbox'ı + bolca kenar payını (ROI sınırlarını) hesaplar.
    inpaint_rgb ve decide_auto_method aynı ROI mantığını kullanmalı ki
    "auto" kararı ile fiili inpaint aynı bölgeye baksın."""
    ys, xs = np.where(mask_for_inpaint > 0)
    if ys.size == 0:
        return None
    h, w = rgb_array.shape[:2]
    mask_h, mask_w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    pad = max(80, int(0.4 * max(mask_h, mask_w)))
    ry0, ry1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    rx0, rx1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    return ry0, ry1, rx0, rx1


def decide_auto_method(rgb_array: np.ndarray, heal_mask: np.ndarray) -> str:
    """"auto" modunda TEK BİR karar üretir: "directional-h", "directional-v",
    "telea" ya da "shiftmap".

    Öncelik sırası:
      1) Maske, ince bir bandın/çizginin ya da net bir sınırın üzerinde mi?
         (_detect_band_axis) Öyleyse YÖN-BAZLI köprüleme ("directional-h"/
         "directional-v") kullanılır - hem Shift-Map'in "yanlış doku
         yapıştırma" sorununu, hem de Telea'nın GENİŞ bir maskeyi İNCE bir
         bandın üzerinde köprüleyememe (iki taraf ortada birleşip bandı
         sıkıştırma) sorununu bir kerede çözer.
      2) Değilse: çevredeki doku yeterince "karmaşıksa" (_local_texture_score)
         Shift-Map, değilse Telea kullanılır.

    ÖNEMLİ: "Tüm Karelere Uygula" toplu işleminde bu fonksiyon HER KARE
    için değil, SADECE BİR KEZ (mesela maskenin işaretlendiği ilk kare
    için) çağrılmalı ve sonucu tüm batch boyunca sabit tutulmalı. Aksi
    halde gerçek video gürültüsü/hareketi yüzünden kare kare farklı
    yöntemler arasında gidip gelinir - bu da videoyu oynatınca göze batan
    bir tutarsızlık/titreme olarak görünür."""
    kernel3 = np.ones((3, 3), np.uint8)
    mask_for_inpaint = cv2.dilate(heal_mask, kernel3, iterations=1)
    bounds = _mask_roi_bounds(rgb_array, mask_for_inpaint)
    if bounds is None:
        return "telea"
    ry0, ry1, rx0, rx1 = bounds
    roi_rgb = rgb_array[ry0:ry1, rx0:rx1]
    roi_mask = mask_for_inpaint[ry0:ry1, rx0:rx1]
    bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)

    axis = _detect_band_axis(bgr, roi_mask)
    if axis is not None:
        return f"directional-{axis}"

    is_textured = _local_texture_score(bgr, roi_mask) >= _TEXTURE_THRESHOLD
    if HAVE_XPHOTO and is_textured:
        return "shiftmap"
    return "telea"


def inpaint_rgb(rgb_array: np.ndarray, heal_mask: np.ndarray, inpaint_radius: int = 7,
                 method: str = "telea") -> np.ndarray:
    """Bir RGB görüntüde, heal_mask'in işaretlediği (0/255) bölgeyi
    Akıllı Doldurma ile onarır ve sonucu RGB olarak döndürür.
    Hem tekil kare düzenlemesi (Canvas.apply_heal) hem de "tüm karelere
    uygula" toplu işlemi (BatchHealWorker) bu fonksiyonu kullanır - mantık
    tek bir yerde olsun diye burada toplandı.

    method:
      - "auto"          : bkz. decide_auto_method - üç yöntem arasında
                          (yön-bazlı köprüleme / Telea / Shift-Map)
                          otomatik seçim yapar.
      - "telea"         : her zaman klasik Telea (yumuşak/bulanık, HER
                          ZAMAN tutarlı, ama GENİŞ+İNCE bant köprülemede
                          zayıf).
      - "shiftmap"      : mümkünse her zaman Shift-Map (dokulu/karmaşık
                          sahnelerde daha gerçekçi, ama düz sınır/bant
                          içeren alanlarda yanlış yama riski taşır).
      - "directional-h" / "directional-v": maskeyi, o eksendeki gerçek
                          komşu piksellerden doğrusal enterpolasyonla
                          doldurur (bkz. _directional_fill) - ince bant/
                          çizgi/düz sınır senaryoları için en güvenlisi.
      "Tüm Karelere Uygula" ile toplu işlerken, video boyunca AYNI karar
      kullanılmalı - aksi halde kare kare farklı yöntemler arasında gidip
      gelmek videoyu oynatınca göze batan bir titreme/tutarsızlık olarak
      görünür. Bu yüzden MainWindow, "auto" seçiliyse kararı SADECE bir kez
      (batch başlamadan önce) veriyor ve tüm kareler için sabitliyor.
      method="auto" sadece TEK kareye elle uygulanan (Canvas.apply_heal)
      durumda kullanılıyor, orada zaten "tutarlılık" diye bir sorun yok.

    HIZ NOTU: İşlem, TÜM kareyi değil, sadece maskenin etrafındaki küçük
    bir bölgeyi (ROI) işler. Özellikle Shift-Map'in maliyeti görüntü
    boyutuyla birlikte hızla arttığı için (1920x1080'lik tam bir karede
    ~10 saniye sürerken, küçük bir logo alanının etrafına kırpılınca
    ~1-3 saniyeye iniyor), bu tek başına en büyük hız kazancını sağlıyor -
    bir ekran kartına (GPU) geçmekten çok daha etkili, çünkü OpenCV'nin bu
    algoritmalarının (ne Telea ne Shift-Map) resmi bir GPU/CUDA sürümü yok.
    ROI kırpmanın Telea/Shift-Map sonucunu DEĞİŞTİRMEDİĞİ ayrıca doğrulandı
    (tam kare ile ROI-kırpılmış çıktı piksel piksel birebir aynı çıktı).
    """
    kernel3 = np.ones((3, 3), np.uint8)
    mask_for_inpaint = cv2.dilate(heal_mask, kernel3, iterations=1)

    bounds = _mask_roi_bounds(rgb_array, mask_for_inpaint)
    if bounds is None:
        return rgb_array
    ry0, ry1, rx0, rx1 = bounds

    roi_rgb = rgb_array[ry0:ry1, rx0:rx1]
    roi_mask = mask_for_inpaint[ry0:ry1, rx0:rx1]

    bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)

    if method == "auto":
        method = decide_auto_method(rgb_array, heal_mask)

    if method in ("directional-h", "directional-v"):
        axis = 'h' if method == "directional-h" else 'v'
        result_bgr = _directional_fill(bgr, roi_mask, axis)
    else:
        use_shiftmap = (method == "shiftmap") and HAVE_XPHOTO
        if use_shiftmap:
            # Shift-Map, girdiyi CIELab renk uzayında bekliyor (parlaklık ve
            # renk bileşenlerini ayrı ele alması, doku eşleşmesini daha
            # isabetli yapıyor). Maske mantığı da cv2.inpaint'in TERSİ:
            # burada SIFIR piksel "doldurulacak alan", 255 ise "geçerli/
            # dokunulmayacak alan" anlamına geliyor.
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
            valid_mask = cv2.bitwise_not(roi_mask)
            result_lab = np.empty_like(lab)
            try:
                cv2.xphoto.inpaint(lab, valid_mask, result_lab,
                                    cv2.xphoto.INPAINT_SHIFTMAP)
                result_bgr = cv2.cvtColor(result_lab, cv2.COLOR_Lab2BGR)
            except cv2.error:
                # Beklenmedik bir OpenCV hatası olursa (ör. çok küçük/uç
                # boyutlu maske), sessizce klasik yönteme düş.
                result_bgr = cv2.inpaint(bgr, roi_mask, inpaint_radius, cv2.INPAINT_TELEA)
        else:
            # "telea" ya da tanınmayan bir değer - güvenli varsayılan Telea.
            result_bgr = cv2.inpaint(bgr, roi_mask, inpaint_radius, cv2.INPAINT_TELEA)

    result_roi_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

    # SORUN: inpaint sonucu, maskenin SERT kenarında doğrudan orijinal
    # görüntüyle birleştiriliyor. Düz gökyüzü/deniz gibi yumuşak
    # gradyanlarda bu sert geçiş, görünür bir "iz/üçgen" olarak fark
    # ediliyor. Çözüm: maskeyi bulanıklaştırıp (Gaussian blur) yumuşak bir
    # alfa haritasına çeviriyoruz, sonra inpaint sonucunu orijinal
    # görüntüyle bu yumuşak alfa ile harmanlıyoruz - böylece kenarda ani
    # bir sıçrama olmuyor.
    alpha = cv2.GaussianBlur(roi_mask.astype(np.float32), (0, 0), sigmaX=4.0)
    alpha = np.clip(alpha / 255.0, 0.0, 1.0)[..., None]
    blended_roi = roi_rgb.astype(np.float32) * (1 - alpha) + result_roi_rgb.astype(np.float32) * alpha

    result = rgb_array.copy()
    result[ry0:ry1, rx0:rx1] = np.clip(blended_roi, 0, 255).astype(np.uint8)
    return result


def _batch_process_one_frame(path: str, heal_mask: np.ndarray, inpaint_radius: int,
                              method: str = "telea") -> bool:
    """Diskteki tek bir kareyi okur, Akıllı Doldurma uygular, üzerine yazar.
    Hem tek-çekirdek yolunda hem de her alt süreç içinde kullanılır."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return False
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != heal_mask.shape[:2]:
        # Bu karenin boyutu (olağanüstü bir durumda) beklenenden farklıysa
        # atla, çökme.
        return False
    result_rgb = inpaint_rgb(rgb, heal_mask, inpaint_radius, method=method)
    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, result_bgr)
    return True


# ProcessPoolExecutor her alt süreci ayrı bir Python yorumlayıcısı olarak
# başlatır (Windows'ta "spawn" ile); maskeyi HER KARE için yeniden
# pickle'layıp göndermek yerine, süreç başına BİR KEZ initializer ile
# gönderip modül-seviyesi bir globale koyuyoruz - böylece binlerce kare
# için gereksiz veri kopyalama/ağ trafiği (IPC) olmuyor.
# "method" burada BİLEREK sabit bir değer ("auto" DEĞİL, "telea" ya da
# "shiftmap"): BatchHealWorker, batch başlamadan önce kararı bir kez verip
# hep aynı yöntemi gönderiyor - böylece kare kare farklı algoritma
# seçilip videoyu oynatınca göze batan bir tutarsızlık/titreme oluşmuyor.
_worker_heal_mask = None
_worker_inpaint_radius = 7
_worker_method = "telea"


def _init_batch_heal_worker(mask_bytes: bytes, mask_shape: tuple, inpaint_radius: int,
                             method: str):
    global _worker_heal_mask, _worker_inpaint_radius, _worker_method
    _worker_heal_mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(mask_shape).copy()
    _worker_inpaint_radius = inpaint_radius
    _worker_method = method


def _batch_worker_entrypoint(path: str) -> bool:
    return _batch_process_one_frame(path, _worker_heal_mask, _worker_inpaint_radius, _worker_method)


class BatchHealWorker(QThread):
    """Sabit konumdaki bir logoyu TEK TEK karelerde fırçalamak yerine, bir
    kez işaretlenen maskeyi diskteki tüm (ya da seçilen aralıktaki)
    kare dosyalarına otomatik uygular.

    method: "telea" ya da "shiftmap" olarak SABİT gelmeli (MainWindow,
    kullanıcı "Otomatik" seçmiş olsa bile kararı batch başlamadan önce bir
    kez verip burayı sabit bir değerle çağırıyor) - böylece video boyunca
    hep aynı algoritma kullanılır, kare kare tutarsızlık/titreme olmaz.

    Her kare tamamen bağımsız işlenebildiği için (birbirine ihtiyaç duymaz),
    bu iş TÜM İŞLEMCİ ÇEKİRDEKLERİNE ProcessPoolExecutor ile paylaştırılır -
    tek çekirdekte sırayla işlemekten kat kat hızlıdır. GPU'nun burada işe
    yaramamasının sebebi, OpenCV'nin kullandığımız inpaint algoritmalarının
    (Telea, Shift-Map) resmi bir CUDA/GPU sürümünün olmaması; ama çok
    çekirdekli bir CPU'da bu şekilde paralelleştirmek benzer bir kazanç
    sağlıyor."""
    progress = pyqtSignal(int, int)   # (işlenen, toplam)
    finished_ok = pyqtSignal(int)     # kaç kare değiştirildi
    finished_err = pyqtSignal(str)

    def __init__(self, edit_dir: str, frame_filenames: list, heal_mask: np.ndarray,
                 inpaint_radius: int = 7, method: str = "telea"):
        super().__init__()
        self.edit_dir = edit_dir
        self.frame_filenames = frame_filenames
        # Diğer thread ile aynı np.ndarray'i paylaşmamak için kopya alıyoruz.
        self.heal_mask = heal_mask.copy()
        self.inpaint_radius = inpaint_radius
        self.method = method
        self._cancel = False
        self._executor = None

    def cancel(self):
        self._cancel = True
        # Henüz başlamamış (kuyrukta bekleyen) görevleri iptal et. Zaten
        # çalışmaya başlamış olanlar tamamlanır (ProcessPoolExecutor bunları
        # yarıda kesmeye izin vermiyor) ama kuyruk hemen boşalır.
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                # cancel_futures parametresi Python 3.9 öncesinde yok;
                # o durumda sadece yeni görev almayı durdur.
                self._executor.shutdown(wait=False)

    def run(self):
        try:
            total = len(self.frame_filenames)
            done = 0
            paths = [os.path.join(self.edit_dir, name) for name in self.frame_filenames]

            # Çok kısa videolarda (az kare) süreç açma maliyeti işin
            # kendisinden pahalı olabilir; bu durumda tek çekirdekte kal.
            workers = max(1, (os.cpu_count() or 2) - 1)
            workers = min(workers, max(1, total))

            if workers <= 1:
                for path in paths:
                    if self._cancel:
                        break
                    if _batch_process_one_frame(path, self.heal_mask, self.inpaint_radius,
                                                 self.method):
                        done += 1
                    self.progress.emit(done, total)
                self.finished_ok.emit(done)
                return

            mask_bytes = self.heal_mask.tobytes()
            mask_shape = self.heal_mask.shape
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_batch_heal_worker,
                initargs=(mask_bytes, mask_shape, self.inpaint_radius, self.method),
            ) as executor:
                self._executor = executor
                futures = {executor.submit(_batch_worker_entrypoint, p): p for p in paths}
                for fut in as_completed(futures):
                    if fut.cancelled():
                        continue
                    if fut.result():
                        done += 1
                    self.progress.emit(done, total)
            self._executor = None
            self.finished_ok.emit(done)
        except Exception as e:
            self.finished_err.emit(str(e))



class Canvas(QWidget):
    """Kareyi ekrana basan ve fırça (klonlama / akıllı doldurma maskesi)
    etkileşimini yöneten widget. Piksel işlemleri doğrudan numpy dizisi
    üzerinde yapılır (hızlı); ekrana basarken numpy arabelleği sıfır
    kopyalamaya yakın şekilde QImage'a sarılır."""

    strokeCommitted = pyqtSignal(object)   # önceki durumu (numpy kopyası) taşır -> undo
    healApplied = pyqtSignal(object)
    statusMessage = pyqtSignal(str)
    zoomChanged = pyqtSignal(float)

    MIN_ZOOM = 1.0
    MAX_ZOOM = 10.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(320, 240)

        self.array = None            # np.uint8 HxWx3, RGB sırası
        self.heal_mask = None        # np.uint8 HxW, 0/255

        self.tool = Tool.CLONE
        self.brush_radius = 22
        self.brush_softness = 35.0   # 0=sert kenar, 100=çok yumuşak geçiş
        self.brush_shape = BrushShape.CIRCLE
        self.brush_angle = 0.0       # şeklin dönüş açısı (derece)

        # Klonlama kaynağının fırçanın içinde canlı önizlenmesi (Photoshop'taki
        # gibi): boyamadan önce "buraya ne damgalanacak" görünür.
        self.show_source_preview = True
        self._preview_buf = None     # QImage'ın gösterdiği tamponu canlı tutar

        self.clone_source = None     # (x, y) görüntü koordinatı
        self.clone_offset = None     # (dx, dy) - kaynağın hedefe göre sabit farkı
        self._painting = False
        self._before_stroke = None   # fırça darbesi başlamadan önceki hal (undo için)
        self._last_widget_pos = None

        # --- Shift ile "cetvel gibi düz çizgi" fırça darbesi ------------- #
        # self._before_stroke, TÜM darbenin (Ctrl+Z ile geri alınacak) en
        # baştaki halini tutar ve darbe boyunca DEĞİŞTİRİLMEZ. Aşağıdaki
        # ikisi ise düz çizgi önizlemesi için kullanılan, darbe SIRASINDA
        # güncellenebilen bir "taban" - Shift'e basılıp bırakıldıkça, o ana
        # kadar çizilenler kalıcı hale gelsin diye ileri kaydırılır.
        self._seg_baseline_array = None
        self._seg_baseline_heal_mask = None
        self._stroke_anchor_img_pt = None   # düz çizginin başlangıç noktası
        self._last_paint_img_pt = None      # serbest-el modunda son damgalanan nokta
        self._shift_was_held = False

        # Yakınlaştırma / kaydırma (zoom & pan)
        self.zoom = 1.0               # 1.0 = pencereye sığdırılmış (taban) görünüm
        self.pan = QPointF(0.0, 0.0)  # taban konuma ek piksel ofseti
        self._panning = False
        self._pan_last_pos = None

    # ------------------------------------------------------------------ #
    def set_frame(self, rgb_array: np.ndarray, keep_clone: bool = False):
        self.array = rgb_array
        h, w = rgb_array.shape[:2]
        self.heal_mask = np.zeros((h, w), dtype=np.uint8)
        if keep_clone and self.clone_source is not None:
            # Kaynak nokta yeni karenin dışında kalırsa (örn. video boyutu
            # değiştiyse) anlamsız olur; bu durumda güvenli şekilde sıfırla.
            sx, sy = self.clone_source
            if not (0 <= sx < w and 0 <= sy < h):
                self.clone_source = None
                self.clone_offset = None
        else:
            self.clone_source = None
            self.clone_offset = None
        self.update()

    def reset_view(self):
        """Yakınlaştırma ve kaydırmayı sıfırlar (yeni video yüklendiğinde
        veya kullanıcı "Sığdır" dediğinde çağrılır)."""
        self.zoom = 1.0
        self.pan = QPointF(0.0, 0.0)
        self.zoomChanged.emit(self.zoom)
        self.update()

    def set_tool(self, tool: str):
        self.tool = tool
        self.clone_source = None
        self.clone_offset = None
        self.update()

    def clear_heal_mask(self):
        if self.heal_mask is not None:
            self.heal_mask.fill(0)
            self.update()

    # ------------------------------------------------------------------ #
    def _view_transform(self):
        """Görüntünün widget içine (zoom ve pan dahil) nasıl yerleştirildiğini
        (ofset dikdörtgeni + ölçek) döndürür."""
        if self.array is None:
            return QRectF(), 1.0
        ih, iw = self.array.shape[:2]
        w, h = max(self.width(), 1), max(self.height(), 1)
        base_scale = min(w / iw, h / ih)
        scale = base_scale * self.zoom
        dw, dh = iw * scale, ih * scale
        x = (w - dw) / 2.0 + self.pan.x()
        y = (h - dh) / 2.0 + self.pan.y()
        return QRectF(x, y, dw, dh), scale

    def widget_to_image(self, pos: QPoint):
        if self.array is None:
            return None
        rect, scale = self._view_transform()
        if scale <= 0:
            return None
        x = (pos.x() - rect.x()) / scale
        y = (pos.y() - rect.y()) / scale
        ih, iw = self.array.shape[:2]
        if 0 <= x < iw and 0 <= y < ih:
            return int(x), int(y)
        return None

    def _zoom_at(self, widget_pos: QPointF, new_zoom: float):
        """new_zoom'a geçerken widget_pos altındaki görüntü noktasını sabit
        tutacak şekilde pan'i yeniden hesaplar (imlecin altına odaklanan
        yakınlaştırma)."""
        if self.array is None:
            return
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, new_zoom))
        if abs(new_zoom - self.zoom) < 1e-6:
            return

        old_rect, old_scale = self._view_transform()
        if old_scale <= 0:
            return
        img_x = (widget_pos.x() - old_rect.x()) / old_scale
        img_y = (widget_pos.y() - old_rect.y()) / old_scale

        ih, iw = self.array.shape[:2]
        w, h = max(self.width(), 1), max(self.height(), 1)
        base_scale = min(w / iw, h / ih)
        new_scale = base_scale * new_zoom
        new_dw, new_dh = iw * new_scale, ih * new_scale
        base_x = (w - new_dw) / 2.0
        base_y = (h - new_dh) / 2.0

        self.zoom = new_zoom
        self.pan = QPointF(widget_pos.x() - base_x - img_x * new_scale,
                            widget_pos.y() - base_y - img_y * new_scale)
        self.zoomChanged.emit(self.zoom)
        self.update()

    def wheelEvent(self, event):
        if self.array is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self._zoom_at(QPointF(event.pos()), self.zoom * factor)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        # Çift tıklama: yakınlaştırmayı sıfırla (pencereye sığdır)
        self.reset_view()

    # ------------------------------------------------------------------ #
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(35, 35, 35))
        if self.array is None:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignCenter,
                              "Bir video sürükleyip bırakın ya da Dosya > Aç ile yükleyin")
            return

        rect, scale = self._view_transform()
        h, w = self.array.shape[:2]
        qimg = QImage(self.array.data, w, h, w * 3, QImage.Format_RGB888)
        painter.drawImage(rect, qimg)

        if self.tool == Tool.HEAL and self.heal_mask is not None and self.heal_mask.any():
            overlay = np.zeros((h, w, 4), dtype=np.uint8)
            overlay[..., 0] = 255  # kırmızı
            overlay[..., 3] = (self.heal_mask.astype(np.float32) * 0.55).astype(np.uint8)
            ov_img = QImage(overlay.data, w, h, w * 4, QImage.Format_RGBA8888)
            painter.drawImage(rect, ov_img)

        # Klonlama kaynağının fırça ucunun içindeki canlı önizlemesi
        if self.tool == Tool.CLONE:
            self._draw_source_preview(painter, rect, scale)

        if self._last_widget_pos is not None:
            r = self.brush_radius * scale
            color = QColor(255, 210, 0) if self.tool == Tool.CLONE else QColor(255, 90, 90)
            # Önizlemenin üstünde kaybolmaması için önce koyu bir "gölge"
            # kontur, sonra asıl renkli kontur çiziliyor.
            painter.setPen(QPen(QColor(0, 0, 0, 160), 3.0))
            self._draw_brush_outline(painter, self._last_widget_pos, r)
            painter.setPen(QPen(color, 1.5))
            self._draw_brush_outline(painter, self._last_widget_pos, r)

            if self.tool == Tool.CLONE and self.clone_source is not None:
                off = self._effective_offset()
                if off is not None:
                    sx = self._last_widget_pos.x() - off[0] * scale
                    sy = self._last_widget_pos.y() - off[1] * scale
                    painter.setPen(QPen(QColor(0, 200, 255), 1.5, Qt.DashLine))
                    self._draw_brush_outline(painter, QPointF(sx, sy), r)

        # Kaynak noktasının kendisi her zaman küçük bir artı ile işaretlensin
        if self.tool == Tool.CLONE and self.clone_source is not None:
            cx = rect.x() + (self.clone_source[0] + 0.5) * scale
            cy = rect.y() + (self.clone_source[1] + 0.5) * scale
            painter.setPen(QPen(QColor(0, 200, 255), 1.5))
            painter.drawLine(QPointF(cx - 6, cy), QPointF(cx + 6, cy))
            painter.drawLine(QPointF(cx, cy - 6), QPointF(cx, cy + 6))

    # ------------------------------------------------------------------ #
    def _brush_polygon(self, center: QPointF, r: float):
        """Seçili fırça şeklinin, verilen merkez ve yarıçap için widget
        koordinatlarındaki köşe noktaları. Daire için None döner."""
        if self.brush_shape == BrushShape.CIRCLE:
            return None
        if self.brush_shape == BrushShape.SQUARE:
            s = r / (2.0 ** 0.5)   # çembere içten teğet kare (bkz. metrik)
            pts = [(-s, -s), (s, -s), (s, s), (-s, s)]
        elif self.brush_shape == BrushShape.DIAMOND:
            pts = [(0, -r), (r, 0), (0, r), (-r, 0)]
        else:  # triangle - tepe yukarı
            import math as _m
            pts = [(_m.cos(_m.radians(a)) * r, -_m.sin(_m.radians(a)) * r)
                   for a in (90.0, 210.0, 330.0)]
        a = np.deg2rad(self.brush_angle)
        ca, sa = float(np.cos(a)), float(np.sin(a))
        return [QPointF(center.x() + px * ca - py * sa,
                        center.y() + px * sa + py * ca) for px, py in pts]

    def _draw_brush_outline(self, painter, center: QPointF, r: float):
        pts = self._brush_polygon(center, r)
        if pts is None:
            painter.drawEllipse(center, r, r)
        else:
            painter.drawPolygon(*pts)

    def _effective_offset(self):
        """Şu anda geçerli olan kaynak-hedef farkı.

        Henüz boyamaya başlanmadıysa (clone_offset None), Photoshop'taki gibi
        davranıyoruz: farkı "imlecin altındaki piksel = kaynak nokta" olacak
        şekilde anlık hesaplıyoruz. Böylece kullanıcı fareyi gezdirirken
        kaynak görüntüyü fırçanın içinde görüp hizalayabiliyor."""
        if self.clone_offset is not None:
            return self.clone_offset
        if self.clone_source is None or self._last_widget_pos is None:
            return None
        img_pt = self.widget_to_image(QPoint(int(self._last_widget_pos.x()),
                                             int(self._last_widget_pos.y())))
        if img_pt is None:
            return None
        return (img_pt[0] - self.clone_source[0], img_pt[1] - self.clone_source[1])

    def _draw_source_preview(self, painter, rect, scale):
        """Fırça ucunun içine, damgalanacak kaynak pikselleri çizer."""
        if (not self.show_source_preview or self.array is None
                or self.clone_source is None or self._last_widget_pos is None):
            return
        img_pt = self.widget_to_image(QPoint(int(self._last_widget_pos.x()),
                                             int(self._last_widget_pos.y())))
        if img_pt is None:
            return
        off = self._effective_offset()
        if off is None:
            return

        x, y = img_pt
        r = max(1, int(self.brush_radius))
        sx, sy = x - off[0], y - off[1]
        h, w = self.array.shape[:2]
        size = 2 * r + 1

        # Kaynak penceresini görüntü sınırlarına kırp
        x0, y0 = sx - r, sy - r
        kx0, ky0 = max(0, -x0), max(0, -y0)
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(w, x0 + size), min(h, y0 + size)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        ww, hh = cx1 - cx0, cy1 - cy0

        kernel = cached_brush_kernel(r, self.brush_softness,
                                     self.brush_shape, self.brush_angle)
        alpha = kernel[ky0:ky0 + hh, kx0:kx0 + ww]

        rgba = np.empty((hh, ww, 4), dtype=np.uint8)
        rgba[..., :3] = self.array[cy0:cy1, cx0:cx1]
        rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        self._preview_buf = np.ascontiguousarray(rgba)  # QImage kopyalamıyor!

        qimg = QImage(self._preview_buf.data, ww, hh, ww * 4, QImage.Format_RGBA8888)
        # Kaynaktaki (cx0, cy0) pikseli, hedefte (cx0+dx, cy0+dy) konumuna denk gelir
        dx0, dy0 = cx0 + off[0], cy0 + off[1]
        target = QRectF(rect.x() + dx0 * scale, rect.y() + dy0 * scale,
                        ww * scale, hh * scale)
        painter.drawImage(target, qimg)

    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event):
        if self.array is None:
            return

        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_last_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        img_pt = self.widget_to_image(event.pos())
        if img_pt is None:
            return

        if self.tool == Tool.CLONE and is_altgr(event.modifiers()):
            self.clone_source = img_pt
            self.clone_offset = None
            self.statusMessage.emit("Klonlama kaynağı ayarlandı - fareyi gezdirerek fırçadaki önizlemeden hizalayın, sonra boyamak için sürükleyin.")
            self.update()
            return

        if event.button() != Qt.LeftButton:
            return

        if self.tool == Tool.CLONE:
            if self.clone_source is None:
                self.statusMessage.emit("Önce AltGr+Sol tık ile bir kaynak nokta seçin.")
                return
            self.clone_offset = (img_pt[0] - self.clone_source[0], img_pt[1] - self.clone_source[1])

        self._painting = True
        self._before_stroke = self.array.copy()   # TÜM darbenin undo tabanı - sabit kalır
        self._seg_baseline_array = self.array.copy()
        self._seg_baseline_heal_mask = (self.heal_mask.copy()
                                         if self.heal_mask is not None else None)
        self._stroke_anchor_img_pt = img_pt
        self._last_paint_img_pt = img_pt
        self._shift_was_held = bool(event.modifiers() & Qt.ShiftModifier)
        self._paint_at(img_pt)
        self.update()

    def _restore_segment_baseline(self):
        """Düz-çizgi önizlemesi için: geçerli segmentin taban haline döner
        (Shift basılı tutulup fare gezdirilirken her karede çağrılır ki
        önceki önizleme kalıntıları kalıcı olmasın)."""
        self.array = self._seg_baseline_array.copy()
        if self.heal_mask is not None and self._seg_baseline_heal_mask is not None:
            self.heal_mask = self._seg_baseline_heal_mask.copy()

    def _commit_segment_baseline(self, new_anchor_img_pt):
        """O ana kadar çizileni KALICI yapar (yeni taban olarak kaydeder) ve
        düz-çizgi çapasını günceller. Shift basılıp bırakıldığı anlarda, ve
        serbest-el boyarken her adımda çağrılır."""
        self._seg_baseline_array = self.array.copy()
        if self.heal_mask is not None:
            self._seg_baseline_heal_mask = self.heal_mask.copy()
        self._stroke_anchor_img_pt = new_anchor_img_pt
        self._last_paint_img_pt = new_anchor_img_pt

    @staticmethod
    def _constrain_to_axis(anchor_pt, target_pt):
        """target_pt'yi, anchor_pt'den başlayan 45°'nin katları bir açıya
        (yatay/dikey/çapraz) kilitleyerek "cetvel gibi düz" bir uç noktaya
        dönüştürür - Shift basılıyken kullanılır."""
        ax, ay = anchor_pt
        tx, ty = target_pt
        dx, dy = tx - ax, ty - ay
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return anchor_pt
        angle = math.atan2(dy, dx)
        step = math.pi / 4.0
        snapped = round(angle / step) * step
        nx = ax + dist * math.cos(snapped)
        ny = ay + dist * math.sin(snapped)
        return (int(round(nx)), int(round(ny)))

    def _paint_line(self, img_pt0, img_pt1):
        """İki görüntü-koordinatı noktası arasını, fırça yarıçapına göre
        sık aralıklarla damgalayarak doldurur - aksi halde hızlı fare
        hareketinde (ya da uzun bir düz çizgide) noktalı/boşluklu bir iz
        kalabilir."""
        x0, y0 = img_pt0
        x1, y1 = img_pt1
        dist = math.hypot(x1 - x0, y1 - y0)
        step = max(1.0, self.brush_radius * 0.35)
        n = max(1, int(dist / step))
        for i in range(1, n + 1):
            t = i / n
            xi = x0 + (x1 - x0) * t
            yi = y0 + (y1 - y0) * t
            self._paint_at((int(round(xi)), int(round(yi))))

    def mouseMoveEvent(self, event):
        if self._panning:
            delta = event.pos() - self._pan_last_pos
            self.pan = QPointF(self.pan.x() + delta.x(), self.pan.y() + delta.y())
            self._pan_last_pos = event.pos()
            self.update()
            return

        self._last_widget_pos = QPointF(event.pos())
        if self._painting and self.array is not None:
            img_pt = self.widget_to_image(event.pos())
            if img_pt is not None:
                shift_held = bool(event.modifiers() & Qt.ShiftModifier)

                if shift_held != self._shift_was_held:
                    # Shift az önce basıldı ya da bırakıldı: o ana kadar
                    # çizileni kalıcı yap, yeni segment buradan başlasın.
                    commit_pt = self._last_paint_img_pt if self._last_paint_img_pt else img_pt
                    self._commit_segment_baseline(commit_pt)
                    self._shift_was_held = shift_held

                if shift_held:
                    # DÜZ ÇİZGİ modu: her karede tabana dönüp, çapadan
                    # (45°'ye kilitlenmiş) hedefe kadar YENİDEN çiz - böylece
                    # fare her yöne kayarken bile çizgi hep düzgün kalır ve
                    # eski önizleme kalıntısı birikmez.
                    target = self._constrain_to_axis(self._stroke_anchor_img_pt, img_pt)
                    self._restore_segment_baseline()
                    self._paint_line(self._stroke_anchor_img_pt, target)
                else:
                    # Serbest el: son noktadan şimdikine kadar ara noktaları
                    # da damgalayarak ilerle (boşluk kalmasın), taban da
                    # birlikte ilerlesin.
                    self._paint_line(self._last_paint_img_pt, img_pt)
                    self._commit_segment_baseline(img_pt)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.CrossCursor)
            return
        if self._painting:
            self._painting = False
            if self.tool == Tool.CLONE and self._before_stroke is not None:
                self.strokeCommitted.emit(self._before_stroke)
            self._before_stroke = None
            self._seg_baseline_array = None
            self._seg_baseline_heal_mask = None
            self._stroke_anchor_img_pt = None
            self._last_paint_img_pt = None

    def leaveEvent(self, event):
        self._last_widget_pos = None
        self.update()

    # ------------------------------------------------------------------ #
    def _paint_at(self, img_pt):
        x, y = img_pt
        r = self.brush_radius
        h, w = self.array.shape[:2]

        if self.tool == Tool.CLONE:
            if self.clone_offset is None:
                return
            sx, sy = x - self.clone_offset[0], y - self.clone_offset[1]

            # Fırça kutusunun hem HEDEF hem KAYNAK tarafını görüntü sınırlarına
            # kırpıyoruz. Eskiden herhangi biri sınırın dışına taşınca tüm
            # adım atlanıyordu; bu da kenarlara/köşelere yaklaşınca fırçanın
            # "çalışmaması" gibi görünüyordu. Aynı kırpma miktarını hem
            # hedefe hem kaynağa uyguluyoruz ki piksel eşleşmesi bozulmasın.
            dx0, dy0 = x - r, y - r          # hedef kutunun sol-üst köşesi
            sx0, sy0 = sx - r, sy - r        # kaynak kutunun sol-üst köşesi
            size = 2 * r + 1

            left_cut = max(0, -dx0, -sx0)
            top_cut = max(0, -dy0, -sy0)
            right_cut = max(0, dx0 + size - w, sx0 + size - w)
            bottom_cut = max(0, dy0 + size - h, sy0 + size - h)

            if left_cut + right_cut >= size or top_cut + bottom_cut >= size:
                return  # fırça tamamen görüntü dışında

            k0, k1 = left_cut, size - right_cut       # çekirdek/kutu içindeki x aralığı
            j0, j1 = top_cut, size - bottom_cut        # çekirdek/kutu içindeki y aralığı

            kernel_full = cached_brush_kernel(r, self.brush_softness,
                                              self.brush_shape, self.brush_angle)
            kernel = kernel_full[j0:j1, k0:k1][..., None]

            dyy0, dyy1 = dy0 + j0, dy0 + j1
            dxx0, dxx1 = dx0 + k0, dx0 + k1
            syy0, syy1 = sy0 + j0, sy0 + j1
            sxx0, sxx1 = sx0 + k0, sx0 + k1

            src = self.array[syy0:syy1, sxx0:sxx1].astype(np.float32)
            dst = self.array[dyy0:dyy1, dxx0:dxx1].astype(np.float32)
            blended = dst * (1 - kernel) + src * kernel
            self.array[dyy0:dyy1, dxx0:dxx1] = blended.astype(np.uint8)

        elif self.tool == Tool.HEAL:
            self._stamp_heal(x, y, r)

    def _stamp_heal(self, x: int, y: int, r: int):
        """Akıllı Doldurma maskesine, seçili fırça şeklini damgalar.
        Görüntü kenarlarında taşan kısımlar kırpılır (eskiden cv2.circle bunu
        kendisi yapıyordu)."""
        mask = cached_shape_mask(r, self.brush_shape, self.brush_angle)
        h, w = self.heal_mask.shape[:2]
        size = 2 * r + 1
        x0, y0 = x - r, y - r
        kx0, ky0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(w, x0 + size), min(h, y0 + size)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sub = mask[ky0:ky0 + (dy1 - dy0), kx0:kx0 + (dx1 - dx0)]
        region = self.heal_mask[dy0:dy1, dx0:dx1]
        region[sub] = 255

    # ------------------------------------------------------------------ #
    def apply_heal(self, inpaint_radius: int = 7, method: str = "telea"):
        if self.array is None or self.heal_mask is None or not self.heal_mask.any():
            return
        before = self.array.copy()
        self.array = inpaint_rgb(self.array, self.heal_mask, inpaint_radius, method=method)
        self.heal_mask.fill(0)
        self.update()
        self.healApplied.emit(before)


# --------------------------------------------------------------------------- #
#  Ana pencere
# --------------------------------------------------------------------------- #
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv",
              ".mpg", ".mpeg", ".m2v", ".mp2", ".mpe", ".mpv", ".ts", ".m2ts",
              ".flv", ".3gp", ".ogv", ".vob", ".asf", ".f4v")
MAX_UNDO_DEPTH = 25


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Kare Editörü - Logo / Nesne Temizleme")
        self.resize(1280, 820)
        self.setAcceptDrops(True)

        self.work_dir = None
        self.orig_dir = None
        self.edit_dir = None
        self.audio_path = None
        self.fps = 25.0
        self.frame_count = 0
        self.current_index = 0
        self.video_path = None

        # Proje kaydetme/açma durumu:
        #  - project_path: bir .vkproj klasörüne kaydedilmişse/oradan açılmışsa yolu.
        #  - is_temp_workdir: True ise work_dir geçicidir (pencere kapanınca silinir);
        #    bir proje kaydedildikten/açıldıktan sonra False olur, çünkü artık
        #    çalışılan klasör kalıcıdır ve kapatılırken SİLİNMEMELİDİR.
        self.project_path = None
        self.is_temp_workdir = True

        self.undo_stack = []
        self.redo_stack = []

        # "Bu Bölgeyi Tüm Karelere Uygula" için arka plan işçisi/ilerleme
        # penceresi (video yüklenene kadar None).
        self._batch_worker = None
        self._batch_progress = None

        self._build_menu()
        self._build_ui()
        self._wire_shortcuts()
        # Sağ Ctrl'ye basıldığında (Akıllı Doldurma aracı seçiliyken) "Doldurmayı
        # Uygula" işlemini tetiklemek için uygulama genelinde tuş olaylarını
        # dinliyoruz - böylece hangi widget'ta odak olursa olsun çalışır.
        QApplication.instance().installEventFilter(self)

    # ------------------------------------------------------------------ #
    def _build_menu(self):
        menu = self.menuBar()
        file_menu = menu.addMenu("&Dosya")

        act_open_video = QAction("Video Aç…", self)
        act_open_video.setShortcut(QKeySequence("Ctrl+O"))
        act_open_video.triggered.connect(self.open_video_dialog)
        file_menu.addAction(act_open_video)

        file_menu.addSeparator()

        act_open_project = QAction("Proje Aç…", self)
        act_open_project.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act_open_project.triggered.connect(self.open_project)
        file_menu.addAction(act_open_project)

        self.act_save_project = QAction("Projeyi Kaydet", self)
        self.act_save_project.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save_project.triggered.connect(self.save_project)
        self.act_save_project.setEnabled(False)
        file_menu.addAction(self.act_save_project)

        self.act_save_project_as = QAction("Projeyi Farklı Kaydet…", self)
        self.act_save_project_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_project_as.triggered.connect(self.save_project_as)
        self.act_save_project_as.setEnabled(False)
        file_menu.addAction(self.act_save_project_as)

        file_menu.addSeparator()

        self.act_export = QAction("Dışa Aktar (Video Olarak)…", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.triggered.connect(self.export_video)
        self.act_export.setEnabled(False)
        file_menu.addAction(self.act_export)

        file_menu.addSeparator()

        act_quit = QAction("Çıkış", self)
        act_quit.setShortcut(QKeySequence("Ctrl+Q"))
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

    # ------------------------------------------------------------------ #
    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # --- Üst araç çubuğu -------------------------------------------------
        top_bar = QHBoxLayout()

        self.btn_open = QPushButton("Video Aç…")
        self.btn_open.clicked.connect(self.open_video_dialog)
        top_bar.addWidget(self.btn_open)

        self.btn_open_project = QPushButton("Proje Aç…")
        self.btn_open_project.clicked.connect(self.open_project)
        top_bar.addWidget(self.btn_open_project)

        self.btn_save_project = QPushButton("💾 Projeyi Kaydet")
        self.btn_save_project.setToolTip("Kısayol: Ctrl+S. Kareleri kalıcı bir .vkproj klasörüne kaydeder,\n"
                                          "pencere kapatılsa bile kaybolmaz.")
        self.btn_save_project.clicked.connect(self.save_project)
        self.btn_save_project.setEnabled(False)
        top_bar.addWidget(self.btn_save_project)

        top_bar.addSpacing(16)

        # Fırça ayarları ikinci bir satıra alındı (üst satır iyice kalabalıktı)
        brush_bar = QHBoxLayout()

        tool_box = QGroupBox("Araç")
        tool_layout = QHBoxLayout(tool_box)
        self.radio_clone = QRadioButton("Klonlama Damgası")
        self.radio_clone.setToolTip(
            "AltGr + Sol Tık: kaynak noktayı ayarla.\n"
            "Shift'i basılı tutarak sürükle: fırçayı cetvel gibi dümdüz "
            "(yatay/dikey/45°) çizer."
        )
        heal_label = ("Akıllı Doldurma (fırça ile işaretle)"
                      if HAVE_XPHOTO else
                      "Akıllı Doldurma (fırça ile işaretle) [opencv-contrib-python kurulu değil]")
        self.radio_heal = QRadioButton(heal_label)
        if not HAVE_XPHOTO:
            self.radio_heal.setToolTip(
                "Daha gerçekçi sonuçlar için:\n"
                "  pip uninstall opencv-python\n"
                "  pip install opencv-contrib-python\n"
                "komutlarıyla contrib sürümünü kurup programı yeniden başlatın.\n\n"
                "İpucu: Shift'i basılı tutarak sürükle: fırçayı cetvel gibi\n"
                "dümdüz (yatay/dikey/45°) çizer."
            )
        else:
            self.radio_heal.setToolTip(
                "İpucu: Shift'i basılı tutarak sürükle: fırçayı cetvel gibi\n"
                "dümdüz (yatay/dikey/45°) çizer - düz kenarlı logo/bant gibi\n"
                "alanları tam hizasında işaretlemek için kullanışlı."
            )
        self.radio_clone.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.radio_clone)
        group.addButton(self.radio_heal)
        self.radio_clone.toggled.connect(self._tool_changed)
        tool_layout.addWidget(self.radio_clone)
        tool_layout.addWidget(self.radio_heal)
        brush_bar.addWidget(tool_box)

        self.heal_method_combo = QComboBox()
        self.heal_method_combo.addItem("Otomatik (önerilen)", "auto")
        self.heal_method_combo.addItem("Yumuşak / Telea (her zaman tutarlı)", "telea")
        if HAVE_XPHOTO:
            self.heal_method_combo.addItem("Dokulu / Shift-Map (elle zorla)", "shiftmap")
        self.heal_method_combo.setCurrentIndex(0)  # Otomatik varsayılan
        self.heal_method_combo.setToolTip(
            "Akıllı Doldurma'nın hangi algoritmayı kullanacağını belirler.\n\n"
            "Otomatik (varsayılan): çevredeki yapıya bakarak üç yöntem\n"
            "arasında kendi karar verir:\n"
            "  - İnce bir bant/çizgi/sınır varsa (siyah bant kenarı, beyaz\n"
            "    bir çizgi/çerçeve gibi) → YÖN-BAZLI köprüleme: her satır/\n"
            "    sütun kendi gerçek komşu piksellerinden doldurulur. Hem\n"
            "    Shift-Map'in 'karışık yama' hem de Telea'nın 'geniş bir\n"
            "    maskeyi ince bir bandın üzerinde köprüleyememe' (bandı\n"
            "    sıkıştırıp iki tarafın ortada birleşmesi) sorununu çözer.\n"
            "  - Böyle bir yapı yoksa ve alan gerçekten dokulu/karmaşıksa\n"
            "    (çim, kumaş, kalabalık...) → daha gerçekçi olan Shift-Map.\n"
            "  - Hiçbiri değilse → klasik Telea.\n"
            "'Tüm Karelere Uygula' ile toplu işlerken bu karar SADECE İLK\n"
            "KAREDE verilip tüm video için sabitlenir - kare kare titreme\n"
            "olmaz.\n\n"
            "Yumuşak / Telea: Otomatik'in verdiği karara güvenmiyorsan ya da\n"
            "sonuç yine de karışık çıkarsa, bunu seçip HER ZAMAN garanti\n"
            "tutarlı (ama biraz daha yumuşak/bulanık) bir sonuç alabilirsin.\n\n"
            "Dokulu / Shift-Map: Otomatik'in kullanmadığı durumlarda bile\n"
            "elle zorlamak istersen - ama düz kenarlı/sınırlı/bantlı\n"
            "alanlarda karışık bir yama riski taşır."
        )
        brush_bar.addWidget(QLabel("Doldurma Yöntemi:"))
        brush_bar.addWidget(self.heal_method_combo)

        brush_bar.addWidget(QLabel("Şekil:"))
        self.shape_combo = QComboBox()
        for label, value in BRUSH_SHAPE_LABELS:
            self.shape_combo.addItem(label, value)
        self.shape_combo.setToolTip(
            "Fırça ucunun biçimi. Kare/üçgen uçlar, düz kenarlı logo ve\n"
            "yazı bloklarını temizlerken daha hizalı damga almanızı sağlar.\n"
            "Kısayol: Shift+S ile şekiller arasında geçiş."
        )
        self.shape_combo.currentIndexChanged.connect(self._shape_changed)
        brush_bar.addWidget(self.shape_combo)

        brush_bar.addWidget(QLabel("Açı:"))
        self.angle_slider = QSlider(Qt.Horizontal)
        self.angle_slider.setRange(0, 359)
        self.angle_slider.setValue(0)
        self.angle_slider.setFixedWidth(100)
        self.angle_slider.setToolTip("Kare/üçgen fırçayı döndürür (daire için etkisizdir).")
        self.angle_slider.valueChanged.connect(self._angle_changed)
        self.angle_slider.setEnabled(False)  # başlangıçta daire seçili
        brush_bar.addWidget(self.angle_slider)
        self.angle_label = QLabel("0°")
        self.angle_label.setFixedWidth(36)
        brush_bar.addWidget(self.angle_label)

        brush_bar.addWidget(QLabel("Boyut:"))
        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setRange(4, 150)
        self.brush_slider.setValue(22)
        self.brush_slider.setFixedWidth(140)
        self.brush_slider.valueChanged.connect(self._brush_changed)
        brush_bar.addWidget(self.brush_slider)
        self.brush_label = QLabel("22 px")
        self.brush_label.setFixedWidth(44)
        brush_bar.addWidget(self.brush_label)

        brush_bar.addWidget(QLabel("Kenar Yumuşatma:"))
        self.softness_slider = QSlider(Qt.Horizontal)
        self.softness_slider.setRange(0, 100)
        self.softness_slider.setValue(35)
        self.softness_slider.setFixedWidth(120)
        self.softness_slider.setToolTip(
            "Klonlama fırçasının kenarlarını yumuşatır. 0 = keskin/sert kenar, "
            "100 = çok yumuşak, geniş geçişli kenar."
        )
        self.softness_slider.valueChanged.connect(self._softness_changed)
        brush_bar.addWidget(self.softness_slider)
        self.softness_label = QLabel("35%")
        self.softness_label.setFixedWidth(36)
        brush_bar.addWidget(self.softness_label)

        self.chk_preview = QCheckBox("Kaynak Önizleme")
        self.chk_preview.setChecked(True)
        self.chk_preview.setToolTip(
            "Açıkken, klonlama kaynağı seçildikten sonra fırçanın içinde\n"
            "damgalanacak görüntü canlı olarak görünür - boyamadan önce\n"
            "hizalamayı görebilirsiniz (Photoshop'taki gibi).\n"
            "Kısayol: P"
        )
        self.chk_preview.toggled.connect(self._preview_toggled)
        brush_bar.addWidget(self.chk_preview)

        self.btn_apply_heal = QPushButton("Doldurmayı Uygula")
        self.btn_apply_heal.setToolTip("Kısayol: Sağ Ctrl (klavyenin sağındaki Ctrl tuşu)")
        self.btn_apply_heal.clicked.connect(self.apply_heal)
        self.btn_apply_heal.setEnabled(False)
        brush_bar.addWidget(self.btn_apply_heal)

        self.btn_apply_heal_all = QPushButton("Bu Bölgeyi Tüm Karelere Uygula")
        self.btn_apply_heal_all.setToolTip(
            "Logo/damga videoda hep AYNI konumdaysa: bölgeyi bu karede bir kez\n"
            "fırçala, sonra bu düğmeye bas - aynı maske otomatik olarak diğer\n"
            "tüm karelere (veya seçeceğin aralığa) uygulanır.\n"
            "Not: Bu işlem her kareyi doğrudan diske yazar; tek tek Geri Al\n"
            "(Ctrl+Z) ile geri alınamaz - gerekirse ilgili kareyi 'Orijinale\n"
            "Döndür' ile eski haline getirebilirsin."
        )
        self.btn_apply_heal_all.clicked.connect(self.apply_heal_to_all_frames)
        self.btn_apply_heal_all.setEnabled(False)
        brush_bar.addWidget(self.btn_apply_heal_all)

        brush_bar.addStretch(1)

        top_bar.addStretch(1)

        self.btn_undo = QPushButton("↶ Geri Al")
        self.btn_undo.clicked.connect(self.undo)
        top_bar.addWidget(self.btn_undo)
        self.btn_redo = QPushButton("↷ Yinele")
        self.btn_redo.clicked.connect(self.redo)
        top_bar.addWidget(self.btn_redo)
        self.btn_revert = QPushButton("Kareyi Orijinale Döndür")
        self.btn_revert.clicked.connect(self.revert_frame)
        top_bar.addWidget(self.btn_revert)
        self.btn_save_frame = QPushButton("Kareyi Kaydet")
        self.btn_save_frame.clicked.connect(lambda: self.save_current_frame(explicit=True))
        top_bar.addWidget(self.btn_save_frame)

        top_bar.addSpacing(16)
        self.zoom_label = QLabel("Yakınlaştırma: %100")
        self.zoom_label.setToolTip(
            "Fare tekerleği: imlecin olduğu noktaya yakınlaştır/uzaklaştır.\n"
            "Orta tuşla sürükle: kaydır (pan).\n"
            "Çift tıkla: pencereye sığdır."
        )
        top_bar.addWidget(self.zoom_label)
        self.btn_fit_view = QPushButton("Sığdır")
        self.btn_fit_view.setToolTip("Yakınlaştırmayı sıfırlayıp görüntüyü pencereye sığdırır (çift tıklamayla aynı).")
        self.btn_fit_view.clicked.connect(lambda: self.canvas.reset_view())
        top_bar.addWidget(self.btn_fit_view)

        root.addLayout(top_bar)
        root.addLayout(brush_bar)

        # --- Kanvas ------------------------------------------------------
        self.canvas = Canvas()
        self.canvas.strokeCommitted.connect(self._on_stroke_committed)
        self.canvas.healApplied.connect(self._on_heal_applied)
        self.canvas.statusMessage.connect(self.statusBar().showMessage)
        self.canvas.zoomChanged.connect(self._zoom_changed)
        root.addWidget(self.canvas, stretch=1)

        # --- Zaman çizelgesi ----------------------------------------------
        timeline = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(36)
        self.btn_prev.clicked.connect(lambda: self.goto_frame(self.current_index - 1))
        timeline.addWidget(self.btn_prev)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self._slider_moved)
        timeline.addWidget(self.frame_slider, stretch=1)

        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(36)
        self.btn_next.clicked.connect(lambda: self.goto_frame(self.current_index + 1))
        timeline.addWidget(self.btn_next)

        self.frame_spin = QSpinBox()
        self.frame_spin.setEnabled(False)
        self.frame_spin.setMinimum(1)
        self.frame_spin.valueChanged.connect(lambda v: self.goto_frame(v - 1))
        timeline.addWidget(self.frame_spin)

        self.frame_total_label = QLabel("/ 0")
        timeline.addWidget(self.frame_total_label)

        root.addLayout(timeline)

        # --- Alt: dışa aktar ------------------------------------------------
        bottom_bar = QHBoxLayout()
        bottom_bar.addStretch(1)
        self.btn_export = QPushButton("Dışa Aktar (Video Olarak Kaydet)")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_video)
        bottom_bar.addWidget(self.btn_export)
        root.addLayout(bottom_bar)

        self.setCentralWidget(central)
        self.statusBar().showMessage(
            "Başlamak için bir video dosyası sürükleyip bırakın ya da Video Aç… butonunu kullanın."
        )
        self._set_editing_enabled(False)

    def _wire_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=self.redo)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.goto_frame(self.current_index - 1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.goto_frame(self.current_index + 1))
        QShortcut(QKeySequence("Shift+S"), self, activated=self._cycle_brush_shape)
        QShortcut(QKeySequence("P"), self, activated=lambda: self.chk_preview.toggle())
        QShortcut(QKeySequence("["), self, activated=lambda: self.brush_slider.setValue(self.brush_slider.value() - 4))
        QShortcut(QKeySequence("]"), self, activated=lambda: self.brush_slider.setValue(self.brush_slider.value() + 4))

    def eventFilter(self, obj, event):
        # Sağ Ctrl kısayolu: Akıllı Doldurma aracı seçiliyken ve fırçayla
        # işaretlenmiş bir alan varken, sağ Ctrl'ye basmak "Doldurmayı
        # Uygula" butonuna basmakla aynı işi yapar. Sol Ctrl'ye dokunmuyoruz
        # ki Ctrl+Z / Ctrl+Y kısayolları (genelde sol Ctrl ile kullanılır)
        # yanlışlıkla doldurma işlemini tetiklemesin.
        if (event.type() == QEvent.KeyPress and event.key() == Qt.Key_Control
                and not event.isAutoRepeat() and is_right_ctrl(event)):
            if (self.radio_heal.isChecked() and self.canvas.heal_mask is not None
                    and self.canvas.heal_mask.any()):
                self.apply_heal()
        return super().eventFilter(obj, event)

    def _set_editing_enabled(self, enabled: bool):
        for w in (self.frame_slider, self.frame_spin, self.btn_prev, self.btn_next,
                  self.btn_undo, self.btn_redo, self.btn_revert, self.btn_save_frame,
                  self.btn_export, self.btn_apply_heal, self.btn_apply_heal_all, self.brush_slider,
                  self.softness_slider, self.radio_clone, self.radio_heal, self.btn_fit_view,
                  self.btn_save_project, self.shape_combo, self.chk_preview,
                  self.heal_method_combo):
            w.setEnabled(enabled)
        self.angle_slider.setEnabled(
            enabled and self.shape_combo.currentData() != BrushShape.CIRCLE)
        for act in (self.act_save_project, self.act_save_project_as, self.act_export):
            act.setEnabled(enabled)
        if not enabled:
            self.btn_apply_heal.setEnabled(False)
            self.btn_apply_heal_all.setEnabled(False)
            self.heal_method_combo.setEnabled(False)
        else:
            # Bu üç kontrol sadece Akıllı Doldurma aracı seçiliyken anlamlı.
            is_heal = self.radio_heal.isChecked()
            self.btn_apply_heal.setEnabled(is_heal)
            self.btn_apply_heal_all.setEnabled(is_heal)
            self.heal_method_combo.setEnabled(is_heal)

    # ------------------------------------------------------------------ #
    #  Sürükle-bırak
    # ------------------------------------------------------------------ #
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            url = event.mimeData().urls()[0]
            if url.isLocalFile() and url.toLocalFile().lower().endswith(VIDEO_EXTS):
                event.acceptProposedAction()

    def dropEvent(self, event):
        url = event.mimeData().urls()[0]
        self.load_video(url.toLocalFile())

    # ------------------------------------------------------------------ #
    #  Video açma / kare çıkarma
    # ------------------------------------------------------------------ #
    def open_video_dialog(self):
        pattern = " ".join(f"*{ext}" for ext in VIDEO_EXTS)
        path, _ = QFileDialog.getOpenFileName(
            self, "Video Seç", "",
            f"Video Dosyaları ({pattern});;Tüm Dosyalar (*)"
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str):
        if not check_ffmpeg():
            QMessageBox.critical(self, "ffmpeg bulunamadı",
                                  "Bu araç için ffmpeg gerekli. Lütfen ffmpeg'i kurup PATH'e ekleyin.")
            return

        self._cleanup_work_dir()
        self.video_path = path
        self.project_path = None
        self.is_temp_workdir = True
        self.work_dir = tempfile.mkdtemp(prefix="frame_editor_")

        self.progress = QProgressDialog("Video hazırlanıyor…", None, 0, 0, self)
        self.progress.setWindowTitle("Lütfen bekleyin")
        self.progress.setCancelButton(None)
        self.progress.setWindowModality(Qt.WindowModal)
        self.progress.setMinimumDuration(0)

        self.extract_worker = ExtractWorker(path, self.work_dir)
        self.extract_worker.progress.connect(self.progress.setLabelText)
        self.extract_worker.finished_ok.connect(self._extract_done)
        self.extract_worker.finished_err.connect(self._extract_failed)
        self.extract_worker.start()
        self.progress.show()

    def _extract_done(self, info: dict):
        self.progress.close()
        self.orig_dir = info["orig_dir"]
        self.edit_dir = info["edit_dir"]
        self.audio_path = info["audio_path"]
        self.fps = info["fps"]
        self.frame_count = info["frame_count"]

        self._setup_frame_navigation(start_index=0)
        self.statusBar().showMessage(
            f"{self.frame_count} kare yüklendi ({self.fps:.2f} fps). "
            "Klonlama için AltGr+Sol tık ile kaynak seçip sürükleyerek boyayın "
            "(fırça şekli: Shift+S, önizleme: P, boyut: [ ve ]). "
            "Kapatmadan/veri kaybetmeden önce 'Projeyi Kaydet' (Ctrl+S) ile kaydetmeyi unutmayın."
        )

    def _extract_failed(self, message: str):
        self.progress.close()
        QMessageBox.critical(self, "Hata", message)

    def _setup_frame_navigation(self, start_index: int = 0):
        """Kare kaydırıcısı/spinbox'ı kare sayısına göre kurar ve verilen
        karede editörü açar. Hem yeni video yüklendiğinde hem de bir proje
        açıldığında kullanılan ortak adım."""
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(self.frame_count - 1, 0))
        self.frame_slider.setValue(start_index)
        self.frame_slider.blockSignals(False)

        self.frame_spin.blockSignals(True)
        self.frame_spin.setRange(1, max(self.frame_count, 1))
        self.frame_spin.setValue(start_index + 1)
        self.frame_spin.blockSignals(False)

        self.frame_total_label.setText(f"/ {self.frame_count}")

        self._set_editing_enabled(True)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.canvas.reset_view()
        self.load_frame(start_index, keep_clone=False)



    # ------------------------------------------------------------------ #
    #  Kare gezinme / kaydetme
    # ------------------------------------------------------------------ #
    def _frame_filename(self, idx: int) -> str:
        return f"{idx + 1:06d}.png"

    def goto_frame(self, new_index: int):
        if self.frame_count == 0:
            return
        new_index = max(0, min(self.frame_count - 1, new_index))
        if new_index == self.current_index and self.canvas.array is not None:
            return
        self.save_current_frame()
        self.load_frame(new_index)

    def load_frame(self, idx: int, keep_clone: bool = True):
        path = os.path.join(self.edit_dir, self._frame_filename(idx))
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            QMessageBox.warning(self, "Uyarı", f"Kare okunamadı: {path}")
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.canvas.set_frame(rgb, keep_clone=keep_clone)
        self.current_index = idx
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._update_undo_buttons()

        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(idx)
        self.frame_slider.blockSignals(False)
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(idx + 1)
        self.frame_spin.blockSignals(False)

    def _slider_moved(self, value):
        self.goto_frame(value)

    def save_current_frame(self, explicit: bool = False):
        if self.canvas.array is None or self.edit_dir is None:
            return
        path = os.path.join(self.edit_dir, self._frame_filename(self.current_index))
        bgr = cv2.cvtColor(self.canvas.array, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr)
        if explicit:
            self.statusBar().showMessage(f"Kare {self.current_index + 1} kaydedildi.", 3000)

    # ------------------------------------------------------------------ #
    #  Araç / fırça
    # ------------------------------------------------------------------ #
    def _tool_changed(self):
        tool = Tool.CLONE if self.radio_clone.isChecked() else Tool.HEAL
        self.canvas.set_tool(tool)
        self.btn_apply_heal.setEnabled(tool == Tool.HEAL)
        self.btn_apply_heal_all.setEnabled(tool == Tool.HEAL)
        self.heal_method_combo.setEnabled(tool == Tool.HEAL)

    def _brush_changed(self, value):
        self.canvas.brush_radius = value
        self.brush_label.setText(f"{value} px")
        self.canvas.update()

    def _shape_changed(self, _index):
        shape = self.shape_combo.currentData()
        self.canvas.brush_shape = shape
        # Daire için dönüş açısının bir anlamı yok
        self.angle_slider.setEnabled(shape != BrushShape.CIRCLE)
        self.canvas.update()

    def _angle_changed(self, value):
        self.canvas.brush_angle = float(value)
        self.angle_label.setText(f"{value}°")
        self.canvas.update()

    def _preview_toggled(self, checked: bool):
        self.canvas.show_source_preview = bool(checked)
        self.canvas.update()

    def _cycle_brush_shape(self):
        if not self.shape_combo.isEnabled():
            return
        nxt = (self.shape_combo.currentIndex() + 1) % self.shape_combo.count()
        self.shape_combo.setCurrentIndex(nxt)
        self.statusBar().showMessage(f"Fırça şekli: {self.shape_combo.currentText()}", 1500)

    def _zoom_changed(self, zoom_value: float):
        self.zoom_label.setText(f"Yakınlaştırma: %{int(round(zoom_value * 100))}")

    def _softness_changed(self, value):
        self.canvas.brush_softness = float(value)
        self.softness_label.setText(f"{value}%")

    # ------------------------------------------------------------------ #
    #  Geri al / yinele / döndür
    # ------------------------------------------------------------------ #
    def _push_undo(self, before_array):
        self.undo_stack.append(before_array)
        if len(self.undo_stack) > MAX_UNDO_DEPTH:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self._update_undo_buttons()

    def _on_stroke_committed(self, before_array):
        self._push_undo(before_array)

    def _on_heal_applied(self, before_array):
        self._push_undo(before_array)

    def undo(self):
        if not self.undo_stack or self.canvas.array is None:
            return
        self.redo_stack.append(self.canvas.array.copy())
        self.canvas.array = self.undo_stack.pop()
        self.canvas.heal_mask.fill(0)
        self.canvas.update()
        self._update_undo_buttons()

    def redo(self):
        if not self.redo_stack or self.canvas.array is None:
            return
        self.undo_stack.append(self.canvas.array.copy())
        self.canvas.array = self.redo_stack.pop()
        self.canvas.heal_mask.fill(0)
        self.canvas.update()
        self._update_undo_buttons()

    def _update_undo_buttons(self):
        self.btn_undo.setEnabled(bool(self.undo_stack))
        self.btn_redo.setEnabled(bool(self.redo_stack))

    def revert_frame(self):
        if self.canvas.array is None or self.orig_dir is None:
            return
        orig_path = os.path.join(self.orig_dir, self._frame_filename(self.current_index))
        bgr = cv2.imread(orig_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        before = self.canvas.array.copy()
        self.canvas.array = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.canvas.heal_mask.fill(0)
        self.canvas.update()
        self._push_undo(before)
        self.statusBar().showMessage(f"Kare {self.current_index + 1} orijinale döndürüldü.", 3000)

    def apply_heal(self):
        method = self.heal_method_combo.currentData()
        self.canvas.apply_heal(method=method)

    # ------------------------------------------------------------------ #
    #  Akıllı Doldurma - sabit konumlu logo/damga için TÜM karelere uygula
    # ------------------------------------------------------------------ #
    def apply_heal_to_all_frames(self):
        if self.canvas.heal_mask is None or not self.canvas.heal_mask.any():
            QMessageBox.information(
                self, "Akıllı Doldurma",
                "Önce fırça ile logonun/damganın olduğu alanı bu karede işaretlemelisin."
            )
            return
        if self.frame_count == 0 or self.edit_dir is None:
            return

        choice = QMessageBox.question(
            self, "Tüm Karelere Uygula",
            f"İşaretlediğin bölge videonun BAŞINDAN SONUNA (toplam {self.frame_count} kare) "
            "hep aynı konumda mı?\n\n"
            "Evet  → tüm videoya uygulanır.\n"
            "Hayır → sadece bu kareden (kare "
            f"{self.current_index + 1}) son kareye kadar uygulanır.\n\n"
            "Not: Bu işlem her kareyi doğrudan diske yazar; tek tek "
            "Geri Al (Ctrl+Z) ile geri alınamaz. Gerekirse tek tek kareyi "
            "'Orijinale Döndür' ile eski haline getirebilirsin.",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            QMessageBox.Yes
        )
        if choice == QMessageBox.Cancel:
            return
        start_idx = 0 if choice == QMessageBox.Yes else self.current_index

        # Şu anki karede (maske hariç) kaydedilmemiş bir şey kalmasın.
        self.save_current_frame()

        frame_filenames = [self._frame_filename(i) for i in range(start_idx, self.frame_count)]
        if not frame_filenames:
            return

        # ÖNEMLİ: "Otomatik" seçiliyse bile, kararı HER KARE için ayrı ayrı
        # değil, SADECE BİR KEZ (şu an ekranda görünen kareye bakarak)
        # veriyoruz ve tüm batch için sabitliyoruz. Aksi halde gerçek video
        # gürültüsü/hareketi yüzünden kare kare Telea/Shift-Map arasında
        # gidip gelinir - bu da videoyu oynatınca "tutarsız/karışık"
        # görünen tam olarak budur. Kullanıcı elle "Telea" ya da
        # "Shift-Map" seçtiyse zaten sabit, dokunmuyoruz.
        method = self.heal_method_combo.currentData()
        if method == "auto":
            method = decide_auto_method(self.canvas.array, self.canvas.heal_mask)
            self.statusBar().showMessage(
                f"Otomatik seçim: bu video için '{method}' yöntemi kullanılacak "
                "(tüm karelerde sabit kalacak).", 6000)

        self._batch_progress = QProgressDialog(
            "Akıllı Doldurma tüm karelere uygulanıyor...", "İptal",
            0, len(frame_filenames), self)
        self._batch_progress.setWindowTitle("Lütfen bekleyin")
        self._batch_progress.setWindowModality(Qt.WindowModal)
        self._batch_progress.setMinimumDuration(0)
        self._batch_progress.setValue(0)

        self._batch_worker = BatchHealWorker(self.edit_dir, frame_filenames,
                                              self.canvas.heal_mask, method=method)
        self._batch_worker.progress.connect(self._on_batch_heal_progress)
        self._batch_worker.finished_ok.connect(self._on_batch_heal_done)
        self._batch_worker.finished_err.connect(self._on_batch_heal_failed)
        self._batch_progress.canceled.connect(self._batch_worker.cancel)

        self._set_editing_enabled(False)
        self._batch_worker.start()

    def _on_batch_heal_progress(self, done: int, total: int):
        if self._batch_progress is not None:
            self._batch_progress.setValue(done)

    def _on_batch_heal_done(self, count: int):
        if self._batch_progress is not None:
            self._batch_progress.close()
            self._batch_progress = None
        self._set_editing_enabled(True)
        self.canvas.heal_mask.fill(0)
        self.canvas.update()
        # Diskteki güncel hali yükle (bu kare de batch içinde yeniden yazıldı).
        self.load_frame(self.current_index)
        self.statusBar().showMessage(f"Akıllı Doldurma {count} kareye uygulandı.", 5000)

    def _on_batch_heal_failed(self, message: str):
        if self._batch_progress is not None:
            self._batch_progress.close()
            self._batch_progress = None
        self._set_editing_enabled(True)
        QMessageBox.critical(self, "Hata", f"Toplu Akıllı Doldurma başarısız:\n{message}")

    # ------------------------------------------------------------------ #
    #  Dışa aktar
    # ------------------------------------------------------------------ #
    def export_video(self):
        self.save_current_frame()
        suggested = "duzenlenmis_video.mp4"
        if self.video_path:
            base, _ = os.path.splitext(os.path.basename(self.video_path))
            suggested = f"{base}_duzenlendi.mp4"
        out_path, _ = QFileDialog.getSaveFileName(self, "Videoyu Kaydet", suggested, "MP4 (*.mp4)")
        if not out_path:
            return

        self.export_progress = QProgressDialog("Video birleştiriliyor…", None, 0, 0, self)
        self.export_progress.setCancelButton(None)
        self.export_progress.setWindowModality(Qt.WindowModal)
        self.export_progress.setMinimumDuration(0)

        self.export_worker = ExportWorker(self.edit_dir, self.fps, self.audio_path, out_path, lossless=True)
        self.export_worker.finished_ok.connect(self._export_done)
        self.export_worker.finished_err.connect(self._export_failed)
        self.export_worker.start()
        self.export_progress.show()

    def _export_done(self, out_path):
        self.export_progress.close()
        QMessageBox.information(self, "Tamamlandı", f"Video kaydedildi:\n{out_path}")

    def _export_failed(self, message):
        self.export_progress.close()
        QMessageBox.critical(self, "Hata", message)

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    #  Proje kaydetme / açma
    # ------------------------------------------------------------------ #
    PROJECT_MANIFEST = "project.json"

    def save_project(self):
        if self.work_dir is None and self.project_path is None:
            return
        if self.project_path:
            self._do_save_project(self.project_path)
        else:
            self.save_project_as()

    def save_project_as(self):
        if self.work_dir is None and self.project_path is None:
            return
        suggested = "Proje.vkproj"
        if self.video_path:
            base, _ = os.path.splitext(os.path.basename(self.video_path))
            suggested = f"{base}.vkproj"
        dest, _ = QFileDialog.getSaveFileName(
            self, "Projeyi Farklı Kaydet", suggested, "Video Editör Projesi (*.vkproj)"
        )
        if not dest:
            return
        if not dest.lower().endswith(".vkproj"):
            dest += ".vkproj"
        self._do_save_project(dest)

    def _do_save_project(self, dest_dir: str):
        self.save_current_frame()
        try:
            current_root = self.work_dir or self.project_path
            if os.path.abspath(dest_dir) != os.path.abspath(current_root or ""):
                os.makedirs(dest_dir, exist_ok=True)
                for sub, src_dir in (("orig", self.orig_dir), ("edit", self.edit_dir)):
                    dst = os.path.join(dest_dir, sub)
                    if os.path.isdir(dst):
                        shutil.rmtree(dst)
                    shutil.copytree(src_dir, dst)

                new_audio_path = None
                if self.audio_path and os.path.isfile(self.audio_path):
                    new_audio_path = os.path.join(dest_dir, os.path.basename(self.audio_path))
                    shutil.copy2(self.audio_path, new_audio_path)

                old_work_dir = self.work_dir
                was_temp = self.is_temp_workdir
                self.work_dir = dest_dir
                self.orig_dir = os.path.join(dest_dir, "orig")
                self.edit_dir = os.path.join(dest_dir, "edit")
                self.audio_path = new_audio_path
                self.is_temp_workdir = False
                if was_temp and old_work_dir and os.path.isdir(old_work_dir):
                    shutil.rmtree(old_work_dir, ignore_errors=True)

            manifest = {
                "app": "VideoKareEditoru",
                "version": 1,
                "video_name": os.path.basename(self.video_path) if self.video_path else None,
                "fps": self.fps,
                "frame_count": self.frame_count,
                "current_index": self.current_index,
                "audio_filename": os.path.basename(self.audio_path) if self.audio_path else None,
            }
            with open(os.path.join(dest_dir, self.PROJECT_MANIFEST), "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)

            self.project_path = dest_dir
            self.is_temp_workdir = False
            self.statusBar().showMessage(f"Proje kaydedildi: {dest_dir}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"Proje kaydedilemedi:\n{e}")

    def open_project(self):
        dest = QFileDialog.getExistingDirectory(
            self, "Proje Klasörünü Seç (.vkproj)", "",
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )
        if not dest:
            return

        manifest_path = os.path.join(dest, self.PROJECT_MANIFEST)
        if not os.path.isfile(manifest_path):
            QMessageBox.warning(self, "Geçersiz Proje",
                                 "Seçilen klasör bir proje gibi görünmüyor "
                                 "(project.json bulunamadı).")
            return
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"Proje okunamadı:\n{e}")
            return

        orig_dir = os.path.join(dest, "orig")
        edit_dir = os.path.join(dest, "edit")
        if not os.path.isdir(orig_dir) or not os.path.isdir(edit_dir):
            QMessageBox.warning(self, "Geçersiz Proje", "Proje klasörü eksik/bozuk görünüyor.")
            return

        frame_count = len(glob.glob(os.path.join(orig_dir, "*.png")))
        if frame_count == 0:
            QMessageBox.warning(self, "Geçersiz Proje", "Proje klasöründe hiç kare bulunamadı.")
            return

        self._cleanup_work_dir()

        self.work_dir = None            # artık geçici değil, proje klasörü kalıcı konum
        self.is_temp_workdir = False
        self.project_path = dest
        self.orig_dir = orig_dir
        self.edit_dir = edit_dir
        self.video_path = manifest.get("video_name")
        self.fps = float(manifest.get("fps", 25.0))
        self.frame_count = frame_count

        audio_filename = manifest.get("audio_filename")
        audio_path = os.path.join(dest, audio_filename) if audio_filename else None
        self.audio_path = audio_path if audio_path and os.path.isfile(audio_path) else None

        start_index = manifest.get("current_index", 0)
        start_index = max(0, min(frame_count - 1, start_index))
        self._setup_frame_navigation(start_index=start_index)
        self.statusBar().showMessage(f"Proje açıldı: {dest} ({frame_count} kare)", 5000)

    # ------------------------------------------------------------------ #
    def _cleanup_work_dir(self):
        # Sadece GEÇİCİ çalışma klasörünü sil; bir .vkproj'a kaydedilmiş/
        # oradan açılmış kalıcı proje klasörüne asla dokunma.
        if self.is_temp_workdir and self.work_dir and os.path.isdir(self.work_dir):
            shutil.rmtree(self.work_dir, ignore_errors=True)
        self.work_dir = None

    def closeEvent(self, event):
        if self.is_temp_workdir and self.work_dir and self.frame_count:
            reply = QMessageBox.question(
                self, "Kaydedilmemiş Proje",
                "Bu videodaki düzenlemeler henüz bir proje olarak kaydedilmedi.\n"
                "Pencere kapanınca çalışmanız kaybolacak.\n\n"
                "Kapatmadan önce projeyi kaydetmek ister misiniz?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save,
            )
            if reply == QMessageBox.Cancel:
                event.ignore()
                return
            if reply == QMessageBox.Save:
                self.save_project()
                if self.is_temp_workdir:
                    # Kullanıcı kaydetme diyaloğunu iptal etti ya da kayıt başarısız
                    # oldu - pencereyi kapatmayalım, veri kaybını önleyelim.
                    event.ignore()
                    return
        self._cleanup_work_dir()
        event.accept()


def apply_dark_theme(app: QApplication):
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(43, 43, 43))
    palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.Base, QColor(30, 30, 30))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.Highlight, QColor(65, 105, 190))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)

    if not check_ffmpeg():
        QMessageBox.warning(None, "ffmpeg bulunamadı",
                             "ffmpeg PATH üzerinde bulunamadı. Kurulum gerekiyor:\n\n"
                             "Windows:  winget install ffmpeg\n"
                             "macOS:    brew install ffmpeg\n"
                             "Linux:    sudo apt install ffmpeg")

    win = MainWindow()
    win.show()

    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        win.load_video(sys.argv[1])

    sys.exit(app.exec_())


if __name__ == "__main__":
    # PyInstaller ile paketlenmiş (--onefile/--onedir) sürümlerde, alt
    # süreçler (ProcessPoolExecutor - bkz. BatchHealWorker) Windows'ta
    # programın kendisini yeniden başlatmaya çalışabilir; freeze_support()
    # bunu düzgün yönetip sonsuz pencere açılmasını engeller. Normal .py
    # çalıştırmada zararsızdır.
    multiprocessing.freeze_support()
    main()
