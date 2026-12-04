[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/contact-nathanealphi/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/contact-nathanealphi/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar v3 — Regime-Blend Breakout Ranker

Program offline yang memberi peringkat game Roblox "undervisited" (di bawah
25.000 visits) yang paling mungkin menembus 100.000 visits dalam 30 hari
ke depan. Program membaca snapshot JSON (`*.in`), lalu menulis daftar
peringkat (`{"ranked": [...]}`) ke file `*.out` yang bersesuaian.

## Cara kerja

Untuk setiap game, program merangkum riwayat kunjungan hariannya menjadi
sinyal-sinyal ringkas: tren log kunjungan (jangka pendek dan seminggu),
level kunjungan terkini, pola lonjakan dan penurunan setelah puncak,
keteraturan naik-turun, serta keterikatan pemain (rasio favorit dan lama
sesi, distandardisasi terhadap seluruh snapshot). Dari sinyal itu program
juga memproyeksikan pertumbuhan 30 hari dengan laju yang meluruh secara
bertahap, lalu membandingkan proyeksi tersebut dengan sisa kunjungan yang
dibutuhkan untuk mencapai 100.000.

Pasar secara keseluruhan diringkas dalam satu angka "drift", yaitu median
tren game-game besar (25.000 visits ke atas). Drift menentukan rezim:

- **Pasar tenang atau naik** (drift di atas −0,0017): dipakai model v3
  dengan 50 fitur. Model ini menggabungkan kantong (bag) pohon
  gradient-boosting dari 15 benih acak dengan regresi logistik: tiap
  benih memberi skor peringkat, rata-ratanya diperingkat ulang sekali
  lagi, lalu hasil peringkat ulang itu dicampur dengan skor peringkat
  logistik dengan bobot 0,75 berbanding 0,25.
  Fitur tambahannya mencakup kekuatan statistik tren, kualitas kecocokan
  garis tren, perilaku setelah puncak, dan interaksi tren dengan drift.
- **Pasar menurun** (drift −0,0017 atau di bawahnya): dipakai model v2
  dengan 28 fitur inti dan 3 benih pohon, yang lebih konservatif untuk
  kondisi tersebut.
- **Pasar jatuh tajam** (drift di bawah −0,017): program mengembalikan
  daftar kosong, karena pada kondisi seperti itu hampir tidak ada game
  kecil yang benar-benar menembus ambang.

Panjang daftar hasil tidak tetap. Program menimbang kandidat teratas
dengan diskon posisi (kandidat di peringkat lebih bawah bernilai lebih
kecil) dan memilih panjang daftar yang memaksimalkan nilai harapan
terdiskon, dengan jumlah breakout yang diharapkan menyesuaikan drift
pasar. Hasilnya: daftar pendek dan selektif saat pasar lesu, lebih
panjang saat pasar menguat.

## Menjalankan

```sh
MAKEFUN_INPUT_DIR=<dir-input> MAKEFUN_OUTPUT_DIR=<dir-output> python3 main.py
```

Tanpa variabel lingkungan, program membaca dari `/input` dan menulis ke
`/output`. Bobot model dimuat dari `model.json` di direktori yang sama
dengan `main.py`. Hanya pustaka standar Python yang dipakai; program
deterministik dan tidak pernah gagal total — input yang rusak
menghasilkan daftar kosong untuk file tersebut.

## Berkas

- `main.py` — implementasi peringkat.
- `model.json` — konstanta model terlatih (pohon, bobot logistik, dan
  parameter pencampuran rezim).
- `LICENSE` — lisensi MIT.
