import findspark
findspark.init()

import re
import time
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

# ==============================================================================
# 1. KHỞI ĐỘNG SPARK & CẤU HÌNH
# ==============================================================================
print(">>> Đang khởi động hệ thống Demo...")
spark = SparkSession.builder \
    .appName("Sentiment_Analysis_Battle_Demo") \
    .master("local[*]") \
    .config("spark.ui.showConsoleProgress", "false") \
    .getOrCreate()
print("✅ Spark đã sẵn sàng!\n")

# ==============================================================================
# 2. TẢI CÁC "CHIẾN BINH" MODEL TỪ HDFS
# ==============================================================================
# Đường dẫn (Phải khớp với file pipeline bạn đã lưu)
path_lr = "hdfs://localhost:9000/user/student/bigdata/saved_models/model_logistic_opt"
path_nb = "hdfs://localhost:9000/user/student/bigdata/saved_models/model_naive_bayes"

print(">>> Đang tải các model...")
try:
    # Load Model 1: Logistic Regression (Recall cao nhất)
    model_lr = PipelineModel.load(path_lr)
    print("✅ [1] Model Logistic Regression (Optimized): Đã tải xong.")
    
    # Load Model 2: Naive Bayes (Tốc độ cao nhất)
    model_nb = PipelineModel.load(path_nb)
    print("✅ [2] Model Naive Bayes: Đã tải xong.")
    
except Exception as e:
    print(f"\n❌ LỖI NGHIÊM TRỌNG: Không tải được model!")
    print(f"Chi tiết: {e}")
    print("👉 Hướng dẫn: Bạn hãy quay lại file Pipeline và chạy cell lưu model (save) trước nhé.")
    spark.stop()
    exit()

# ==============================================================================
# 3. HÀM XỬ LÝ & DỰ ĐOÁN (CORE LOGIC)
# ==============================================================================
def predict_battle(text_raw):
    if not text_raw or text_raw.strip() == "": return

    # --- BƯỚC 1: TIỀN XỬ LÝ (QUAN TRỌNG NHẤT) ---
    # Phải làm sạch giống hệt lúc train thì model mới hiểu
    text_clean = text_raw.lower()                  # Chuyển chữ thường
    text_clean = re.sub(r"[^a-zA-Z0-9\s]", "", text_clean) # Bỏ dấu câu
    text_clean = text_clean.strip()

    # Tạo DataFrame input (Tên cột phải là 'text_finished')
    df_input = spark.createDataFrame([(text_clean,)], ["text_finished"])
    
    print("\n" + "="*65)
    print(f"📝 Review gốc:     '{text_raw}'")
    print(f"⚙️  Máy nhìn thấy:  '{text_clean}'")
    print("="*65)
    
    # --- CHIẾN BINH 1: LOGISTIC REGRESSION ---
    start_lr = time.time()
    pred_lr = model_lr.transform(df_input).select("prediction", "probability").collect()[0]
    time_lr = time.time() - start_lr
    
    res_lr = "KHEN (Positive) 👍" if pred_lr.prediction == 1 else "CHÊ (Negative) 👎"
    prob_lr = pred_lr.probability[int(pred_lr.prediction)] * 100
    
    # --- CHIẾN BINH 2: NAIVE BAYES ---
    start_nb = time.time()
    pred_nb = model_nb.transform(df_input).select("prediction", "probability").collect()[0]
    time_nb = time.time() - start_nb
    
    res_nb = "KHEN (Positive) 👍" if pred_nb.prediction == 1 else "CHÊ (Negative) 👎"
    prob_nb = pred_nb.probability[int(pred_nb.prediction)] * 100

    # --- HIỂN THỊ KẾT QUẢ SO SÁNH ---
    print(f"{'MODEL':<25} | {'KẾT QUẢ':<20} | {'ĐỘ TIN CẬY':<10} | {'THỜI GIAN'}")
    print("-" * 75)
    
    # In dòng Logistic
    print(f"{'Logistic (Weighted)':<25} | {res_lr:<20} | {prob_lr:.2f}%     | {time_lr:.4f}s")
    
    # In dòng Naive Bayes
    print(f"{'Naive Bayes':<25} | {res_nb:<20} | {prob_nb:.2f}%     | {time_nb:.4f}s")
    
    print("-" * 75)

    # --- SO SÁNH & KẾT LUẬN ---
    if pred_lr.prediction != pred_nb.prediction:
        print("⚠️  TRANH CÃI: Hai model đưa ra kết quả khác nhau!")
    elif prob_lr < 60:
        print("⚠️  LƯỠNG LỰ: Máy không chắc chắn lắm (Độ tin cậy < 60%).")
    else:
        print("✅ ĐỒNG THUẬN: Cả 2 model đều nhất trí.")

# ==============================================================================
# 4. VÒNG LẶP CHÍNH (MAIN APP)
# ==============================================================================
print("\n" + "#"*50)
print("   CHƯƠNG TRÌNH DEMO PHÂN TÍCH CẢM XÚC (BATTLE MODE)")
print("   (Gõ 'exit' để thoát)")
print("#"*50)

while True:
    user_input = input("\n✍️  Nhập nhận xét của bạn (Tiếng Anh): ")
    
    if user_input.lower() in ['exit', 'quit', 'thoat']:
        print("\nCảm ơn bạn đã sử dụng hệ thống. Tạm biệt! 👋")
        break
    
    try:
        predict_battle(user_input)
    except Exception as e:
        print(f"❌ Có lỗi xảy ra: {e}")