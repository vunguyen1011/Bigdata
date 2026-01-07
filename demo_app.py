import streamlit as st
import findspark
findspark.init()

from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, lower, regexp_replace, trim

# 1. CẤU HÌNH TRANG WEB
st.set_page_config(page_title="So Sánh AI Model", page_icon="⚖️", layout="wide")

st.title("⚖️ So Sánh: Logistic Regression vs Naive Bayes")
st.markdown("""
Nhập bình luận để xem 2 mô hình đánh giá khác nhau như thế nào.
- **Logistic Regression (Optimized):** Đã tối ưu để bắt lỗi (Recall cao).
- **Naive Bayes:** Mô hình cơ bản, tốc độ nhanh.
""")

# 2. KHỞI TẠO SPARK
@st.cache_resource
def init_spark():
    spark = SparkSession.builder \
        .appName("Demo_Streamlit_App") \
        .master("local[*]") \
        .config("spark.hadoop.fs.defaultFS", "hdfs://localhost:9000") \
        .getOrCreate()
    return spark

spark = init_spark()

# 3. LOAD CẢ 2 MODEL (QUAN TRỌNG)
@st.cache_resource
def load_models():
    # --- LƯU Ý: NẾU BẠN ĐÃ TẢI VỀ LOCAL THÌ SỬA ĐƯỜNG DẪN TẠI ĐÂY ---
    # Ví dụ Local: "file:///home/hdoop/Bigdata/model_logistic_opt_local"
    
    path_lr = "hdfs://localhost:9000/user/student/bigdata/saved_models/model_logistic_opt"
    path_nb = "hdfs://localhost:9000/user/student/bigdata/saved_models/model_naive_bayes"
    
    model_lr = PipelineModel.load(path_lr)
    model_nb = PipelineModel.load(path_nb)
    
    return model_lr, model_nb

try:
    with st.spinner('Đang tải cả 2 mô hình...'):
        lr_model, nb_model = load_models()
    st.success("✅ Đã load thành công cả Logistic Regression và Naive Bayes!")
except Exception as e:
    st.error(f"Lỗi load model (Kiểm tra lại HDFS hoặc đường dẫn): {e}")
    st.stop()

# 4. GIAO DIỆN NHẬP LIỆU
review_text = st.text_area("Nhập nội dung Review (Tiếng Anh):", height=80, 
                           placeholder="Ví dụ: The product is cheap but the quality is terrible.")

if st.button("🔍 So sánh ngay", type="primary"):
    if not review_text.strip():
        st.warning("Vui lòng nhập nội dung review!")
    else:
        # XỬ LÝ DỮ LIỆU
        df_input = spark.createDataFrame([(review_text,)], ["raw_text"])
        df_clean = df_input.withColumn("text_finished", trim(lower(col("raw_text")))) \
                           .withColumn("text_finished", regexp_replace(col("text_finished"), "[^a-z0-9\\s]", ""))
        
        # --- DỰ ĐOÁN BẰNG MODEL 1 (LOGISTIC) ---
        res_lr = lr_model.transform(df_clean).select("prediction", "probability").collect()[0]
        label_lr = res_lr['prediction']
        conf_lr = res_lr['probability'][int(label_lr)] * 100
        
        # --- DỰ ĐOÁN BẰNG MODEL 2 (NAIVE BAYES) ---
        res_nb = nb_model.transform(df_clean).select("prediction", "probability").collect()[0]
        label_nb = res_nb['prediction']
        conf_nb = res_nb['probability'][int(label_nb)] * 100
        
        # 5. HIỂN THỊ KẾT QUẢ SO SÁNH
        st.divider()
        col1, col2 = st.columns(2)
        
        # CỘT TRÁI: LOGISTIC REGRESSION
        with col1:
            st.header("🤖 Logistic Regression")
            st.caption("(Model tối ưu Recall)")
            if label_lr == 1.0:
                st.success(f"🟢 KHEN - {conf_lr:.1f}%")
            else:
                st.error(f"🔴 CHÊ - {conf_lr:.1f}%")
            st.progress(int(conf_lr))

        # CỘT PHẢI: NAIVE BAYES
        with col2:
            st.header("🤖 Naive Bayes")
            st.caption("(Model cơ bản)")
            if label_nb == 1.0:
                st.success(f"🟢 KHEN - {conf_nb:.1f}%")
            else:
                st.error(f"🔴 CHÊ - {conf_nb:.1f}%")
            st.progress(int(conf_nb))

        # SO SÁNH NHANH
        st.divider()
        if label_lr == label_nb:
            st.info("💡 **Nhận xét:** Cả 2 mô hình đều đồng ý kiến!")
        else:
            st.warning("⚠️ **Phát hiện thú vị:** 2 mô hình đang tranh cãi! (Đây là case hay để đưa vào báo cáo)")

# Footer
st.markdown("---")
st.caption("Demo Project Big Data")