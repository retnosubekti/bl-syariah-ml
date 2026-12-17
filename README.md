# ML Views untuk Portofolio Black-Litterman Saham Syariah Indonesia

Aplikasi web (Python + Streamlit) untuk membentuk *views* Black-Litterman dari tiga sumber yang dapat dikombinasikan:
1. **Subjektif** (feeling investor): slider cepat -5..+5 atau tabel views absolut/relatif, dengan tingkat keyakinan (Idzorek).
2. **Moving average MA-k**: nilai k diisi pengguna (boleh beberapa sekaligus, mis. 3, 6, 12).
3. **Machine learning**: Random Forest dan XGBoost (walk-forward, tanpa look-ahead).

Disertai penyesuaian syariah (zakat 2,5%/tahun, purifikasi per saham, tanpa short selling, sukuk sebagai aset bebas risiko),
backtest bulanan, uji Jobson-Korkie, dan ekspor hasil.

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py

Docker: `docker build -t blsyariah . && docker run -p 8501:8501 blsyariah`

## Publikasi
- Streamlit Community Cloud atau Hugging Face Spaces (SDK Streamlit): unggah folder ini beserta `requirements.txt`.
- Untuk rilis jurnal, arsipkan versi kode di Zenodo (DOI) dan cantumkan di naskah.

## Data studi kasus
Mode *Simulasi* hanya demonstrasi teknis. Untuk hasil empiris gunakan *Unggah CSV* (kolom pertama tanggal, kolom lain harga
penutupan disesuaikan per saham, lihat `data/contoh_harga_format.csv` untuk format) atau mode Yahoo Finance.
Saham bawaan (TLKM, ICBP, KLBF, ANTM, UNVR) hanyalah **kandidat**; verifikasi status Daftar Efek Syariah OJK untuk
periode sampel sebelum dipakai.

    python case_study.py --source csv --csv data/harga.csv --k 3,6,12

## Pengujian
    pytest -q       # 17 uji mesin + 3 uji antarmuka

## Batasan
Ramalan return bulanan sangat bising; views ML cenderung lemah dan hasil peka terhadap periode, hiperparameter,
dan nilai τ, κ. Ini alat riset, bukan nasihat investasi.
