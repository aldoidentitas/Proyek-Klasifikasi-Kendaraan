# File predict.py — diambil dari sel prediksi pada notebook proyek.
import sys
import numpy as np
import joblib
from PIL import Image

model = joblib.load("model_terbaik.pkl")

nama_kelas = {
    0: "Pesawat",
    1: "Mobil",
    2: "Kapal"
}

def prediksi_gambar(lokasi_gambar):
    gambar = Image.open(lokasi_gambar).convert("RGB")
    gambar = gambar.resize((16, 16))

    data = np.array(gambar).reshape(1, -1) / 255.0

    hasil = model.predict(data)[0]
    probabilitas = model.predict_proba(data)[0]

    print("\nGambar:", lokasi_gambar)
    print("Hasil prediksi:", nama_kelas[int(hasil)])
    print(
        "Tingkat keyakinan:",
        round(float(np.max(probabilitas)) * 100, 2),
        "%"
    )

if len(sys.argv) < 2:
    print("Gunakan: python predict.py gambar1.jpg gambar2.jpg")
else:
    for file_gambar in sys.argv[1:]:
        prediksi_gambar(file_gambar)