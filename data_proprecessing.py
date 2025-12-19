import findspark
findspark.init()

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat, lit, lower, regexp_replace, concat_ws, trim, length
from pyspark.ml.feature import Tokenizer, StopWordsRemover

# 1. KHỞI TẠO SPARK
spark = SparkSession.builder \
    .appName("1_Preprocessing_Strict_Recommended_Only") \
    .master("local[*]") \
    .config("spark.hadoop.fs.defaultFS", "hdfs://localhost:9000") \
    .getOrCreate()

input_path = "hdfs://localhost:9000/user/student/bigdata/data.csv"
output_path = "hdfs://localhost:9000/user/student/bigdata/processed_data_final"

print(f">>> Đang đọc dữ liệu từ: {input_path}")

try:
    # ==========================================================
    # 1. ĐỌC DỮ LIỆU (BẮT BUỘC PHẢI DÙNG CODE NÀY ĐỂ KHÔNG LỖI)
    # ==========================================================
    # Thêm quote, escape, multiLine để sửa lỗi trôi cột do dấu phẩy/xuống dòng
    df = spark.read.csv(input_path, header=True, inferSchema=True, 
                        quote='"', escape='"', multiLine=True)
    
    initial_count = df.count()
    print(f"--> Đã đọc {initial_count} dòng dữ liệu thô.")
    
    print(">>> Đang lọc dữ liệu: Chỉ giữ lại dòng có Label 'is_recommended'...")

  
    
    # 1. Xóa tất cả các dòng mà is_recommended bị Null
    df_clean = df.na.drop(subset=["is_recommended"])
    
    # 2. Ép kiểu về số nguyên (0 hoặc 1)
    # Bước này sẽ biến những dữ liệu rác còn sót lại (nếu có) thành Null
    df_labeled = df_clean.withColumn("label", col("is_recommended").cast("integer"))
    
    # 3. Chỉ giữ lại đúng nhãn 0 và 1 (Loại bỏ Null do ép kiểu hoặc số lạ)
    df_labeled = df_labeled.filter((col("label") == 0) | (col("label") == 1))

    # ==========================================================
    # 3. LÀM SẠCH TEXT
    # ==========================================================
    print(">>> Đang xử lý văn bản...")
    
    # Điền rỗng cho text bị null
    df_labeled = df_labeled.fillna({"review_text": "", "review_title": ""})
    
    # Gộp Title + Text
    df_merged = df_labeled.withColumn("raw_content", concat(col("review_text"), lit(" "), col("review_title")))
    
    # Chuẩn hóa: Chữ thường, xóa ký tự lạ, cắt khoảng trắng
    df_text = df_merged.withColumn("clean_text_temp", trim(lower(col("raw_content")))) \
                       .withColumn("clean_text_temp", regexp_replace(col("clean_text_temp"), "[^a-z0-9\\s]", ""))

    # Tách từ
    tokenizer = Tokenizer(inputCol="clean_text_temp", outputCol="words_token")
    df_tokenized = tokenizer.transform(df_text)
    
    # Xóa từ vô nghĩa
    remover = StopWordsRemover(inputCol="words_token", outputCol="words_clean")
    df_no_stopw = remover.transform(df_tokenized)

    # Nối lại thành câu
    df_final = df_no_stopw.withColumn("text_finished", concat_ws(" ", col("words_clean")))
    


    
    # 4. LƯU KẾT QUẢ
 
    final_output = df_final.select("text_finished", "label")
    final_count = final_output.count()
    
    print(f"--> SỐ LƯỢNG DÒNG SẠCH CUỐI CÙNG: {final_count}")
    print(f"--> Đã loại bỏ: {initial_count - final_count} dòng (Null Label hoặc Rác)")

    print(f">>> Đang lưu xuống: {output_path}")
    final_output.write.mode("overwrite").parquet(output_path)
    
    print(">>> HOÀN THÀNH!")

except Exception as e:
    print("\n!!! LỖI XẢY RA !!!")
    print(e)

finally:
    spark.stop()