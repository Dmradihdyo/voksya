# Konfigurasi Pipeline AI BISINDO VOKSYA
# Konsisten antara Python (training) dan JavaScript (ONNX Runtime Web)

SEQ_LEN = 30
NUM_HAND_LANDMARKS = 21
# Hybrid tangan + jangkar tubuh atas (mata, mulut, bahu):
# 2*21*3 (126 bentuk jari) + 2 flags + 2*3 wrist traj (6) + 2*8 body anchors (16) = 150 fitur/frame
POSE_INDICES = [0, 2, 5, 9, 10, 11, 12]
BODY_ANCHOR_DIM = 16
NUM_FEATURES = 150

# 18 Kata (K01_AKU .. K21_KUE tanpa K04/K05/K08) + 26 Huruf (ALFABET/A .. Z)
ALPHABET = [chr(c) for c in range(ord("a"), ord("z") + 1)]

WORDS = [
    "aku",
    "kamu",
    "dia",
    "mulut",
    "mata",
    "ibu",
    "bapak",
    "makan",
    "minum",
    "membaca",
    "menulis",
    "belajar",
    "takut",
    "senang",
    "sekolah",
    "tinggi",
    "pendek",
    "kue",
]

VOCABULARY = WORDS + ALPHABET

CONFIDENCE_ACCEPT = 0.80
CONFIDENCE_MAYBE = 0.50
