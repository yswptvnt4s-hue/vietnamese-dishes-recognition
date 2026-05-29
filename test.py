import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt  # Thêm thư viện này để hiển thị ảnh

class_names = ['Banh bot loc', 'Banh mi', 'Bun dau mam tom', 'Ca kho to', 'Com tam', 'Nem chua'] 

model = tf.keras.models.load_model('dish.h5')

ten_anh_le = '9.png'

if os.path.exists(ten_anh_le):
    img_raw = tf.io.read_file(ten_anh_le)
    img_tensor = tf.image.decode_image(img_raw, channels=3)
    img_resized = tf.image.resize(img_tensor, [224, 224])
    
    img_display = img_resized.numpy() / 255.0 
    
    img_final = np.expand_dims(img_resized, axis=0) 

    predictions = model.predict(img_final)
    vi_tri_dung_nhat = np.argmax(predictions[0])
    ket_qua = class_names[vi_tri_dung_nhat]
    do_tu_tin = predictions[0][vi_tri_dung_nhat] * 100
    
    plt.figure(figsize=(6, 6))
    plt.imshow(img_display)
    plt.title(f"Dự đoán: {ket_qua} ({do_tu_tin:.2f}%)", fontsize=14, color='green', fontweight='bold')
    plt.axis('off') 
    plt.show()
    

    print("\n" + "*"*40)
    print(f" KẾT QUẢ DỰ ĐOÁN: {ket_qua.upper()}")
    print(f" Độ tự tin của mô hình: {do_tu_tin:.2f}%")
    print("*"*40 + "\n")
else:
    print(f"[LỖI] Không tìm thấy tấm ảnh '{ten_anh_le}'")