[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/contact-nathanealphi/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/contact-nathanealphi/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar v4 — Compact Distilled Breakout Ranker

Program offline yang memberi peringkat game Roblox "undervisited" (di bawah
25.000 visits) yang paling mungkin menembus 100.000 visits dalam 30 hari
ke depan. Program membaca snapshot JSON (`*.in`), lalu menulis daftar
peringkat (`{"ranked": [...]}`) ke file `*.out` yang bersesuaian. Versi 4
mempertahankan logika fitur dan rezim v3, tetapi modelnya diganti versi
ringkas hasil distilasi terkuantisasi 8-bit: berkas model menyusut dari
ratusan kilobyte menjadi sekitar 20 kilobyte.

## Cara kerja

Untuk setiap game, program merangkum riwayat kunjungan hariannya menjadi
sinyal ringkas: tren log kunjungan (jangka pendek dan seminggu, termasuk
kemiringan Theil–Sen dan kualitas kecocokan garis tren), level terkini,
pola lonjakan dan penurunan setelah puncak, keteraturan naik-turun, serta
keterikatan pemain (rasio favorit dan lama sesi, distandardisasi terhadap
seluruh snapshot). Program juga memproyeksikan pertumbuhan 30 hari dengan
laju yang meluruh bertahap, lalu membandingkannya dengan sisa kunjungan
yang dibutuhkan untuk mencapai 100.000.

Pasar secara keseluruhan diringkas dalam satu angka "drift", yaitu median
tren game-game besar (25.000 visits ke atas). Drift menentukan rezim:

- **Pasar tenang atau naik** (drift di atas −0,0017): dipakai model v3
  dengan 50 fitur. Kantong 15 benih pohon gradient-boosting v3 didistilasi
  menjadi satu model siswa tunggal berisi 120 pohon kedalaman 4 yang
  meniru rata-rata peringkat kantong itu. Skor siswa diperingkat, lalu
  dicampur dengan skor peringkat regresi logistik berbobot 0,75 : 0,25.
- **Pasar menurun** (drift −0,0017 atau di bawahnya): dipakai model v2
  dengan 28 fitur inti, diwakili satu GBM 180 pohon dengan laju belajar
  sepertiga aslinya, lebih konservatif untuk kondisi tersebut.
- **Pasar jatuh tajam** (drift di bawah −0,017): program mengembalikan
  daftar kosong, karena pada kondisi seperti itu hampir tidak ada game
  kecil yang benar-benar menembus ambang.

Kedua model disimpan terkuantisasi di `model.json` sebagai blob base85:
ambang pohon 8-bit afin per fitur terhadap rentang tersimpan, nilai daun
8-bit berskala 32, bobot logistik 16-bit. Subpohon terpotong diperluas
menjadi pohon penuh saat pengkodean, sehingga inferensi cukup menelusuri
pohon heap-indexed lengkap. Decode divalidasi ketat — mode tak dikenal,
rentang fitur tak lengkap, atau panjang blob tak cocok membuat submodel
ditolak dan menghasilkan daftar kosong alih-alih galat.

Panjang daftar hasil tidak tetap: program menimbang kandidat teratas
dengan diskon posisi dan memilih panjang yang memaksimalkan nilai
harapan terdiskon, dengan jumlah breakout yang diharapkan menyesuaikan
drift (12, 7, 5, atau 3) — pendek dan selektif saat pasar lesu, lebih
panjang saat pasar menguat.

## Menjalankan

```sh
MAKEFUN_INPUT_DIR=<dir-input> MAKEFUN_OUTPUT_DIR=<dir-output> python3 main.py
```

Tanpa variabel lingkungan, program membaca dari `/input` dan menulis ke
`/output`. Bobot model dimuat dari `model.json` di direktori yang sama
dengan `main.py`. Hanya pustaka standar Python yang dipakai; program
deterministik (masukan yang sama selalu menghasilkan keluaran yang sama
persis) dan tidak pernah gagal total — input yang rusak menghasilkan
daftar kosong untuk file tersebut.

## Berkas

- `main.py` — implementasi peringkat: fitur, decode model terkuantisasi,
  inferensi siswa, pemilihan panjang daftar.
- `model.json` — model terdistilasi: blob base85 berisi pohon dan bobot
  logistik terkuantisasi, rentang fitur, parameter pencampuran dan rezim.
- `LICENSE` — lisensi MIT.
