# Klasifikasi Jenis Sampah Berbasis Citra Menggunakan Model deep learning ResNet-50 

# Deskripsi : 
- Hanya Bisa Memprediksi 4 Jenis Sampah Yaitu 
 - Biological
 - glass
 - plastic
 - paper
- Sistem ini mampu mengenali dan membedakan 4 jenis sampah, seperti Biological, glass, plastic, dan paper secara otomatis melalui analisis gambar. Dengan teknik preprocessing dan augmentasi data, model dilatih untuk mengekstraksi fitur penting tiap sampah sehingga menghasilkan klasifikasi yang akurat. Hasil penelitian ini dapat mendukung pengelolaan sampah yang lebih efisien dan ramah lingkungan.

# Fitur : 
- User mengunggah gambar jenis sampah diantara 4 jenis yang diatas 
- Tekan Button Prediksi Untuk menentukan jenis sampah nya
- Model melakukan Proses
- Output/Hasil nya Jenis Sampah dan Tingkat Kepastian

# Teknologi : 
- Backend : Menggunakan Python (Flask)
- Frontend : Menggunakan Javascript (React JS) dan CSS
- Deployment : Menggunakan Vercel Dan Railway

# Dataset : 
- https://www.kaggle.com/datasets/mostafaabla/garbage-classification/data

# Cara Instal Dan Gunakan Di LocalHost : 
- git clone https://github.com/UasKelompokAstra/backend
- New Terminal Pada TextEditor anda
- cd UasKelompokAstra
- cd backend
- lakukan instal library yang ada requirements.txt " pip install -r requirements.txt "
- Diterminal jalankan python app.py untuk menjalankan server flasknya
- Setelah itu akan mendapatkan link http://localhost:5000
- buka browser / postman untuk menampilkan output dari API tersebut

# Link Akses Online 
- https://web-production-6dc474.up.railway.app/

# Diagram Flowchart
![Flowchart](Uas_MachineLearning.jpg)
