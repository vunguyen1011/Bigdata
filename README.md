link csv =https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews?select=reviews_0-250.csv

*Khởi chạy hdfs 
./start-dfs.sh
./start-yarn.sh

*Đẩn file lên hdfs 
hdfs dfs -put "local" /user/student/bigdata
hdfs dfs -mv /user/student/bigdata/reviews_0-250.csv 
/user/student/bigdata/data.csv

1. review_data.ipynb
Kiểm tra sơ bộ dữ liệu thô (Raw Data), kiểm tra schema, null và tính nhất quán trước khi xử lý.

2. data_preprocessing.py
Script Python thực hiện làm sạch dữ liệu (Data Cleaning): chuyển chữ thường, xóa ký tự đặc biệt, lọc dữ liệu rác và lưu ra chuẩn Parquet.

3. exploration_data.ipynb
Phân tích khám phá (EDA): Vẽ biểu đồ phân bố nhãn (Pie Chart), so sánh độ dài bình luận, và trực quan hóa WordCloud (Top từ khóa Khen/Chê).

4. pipeline.ipynb
Xây dựng Pipeline hoàn chỉnh: Tokenizer -> Vectorizer -> Model. Huấn luyện 2 mô hình (Logistic & Naive Bayes), đánh giá Recall/Precision và lưu model (Save Model) xuống HDFS.

5. demo.py
Ứng dụng Console tương tác. Tải model đã lưu từ HDFS, tích hợp bộ xử lý tiền xử lý (Preprocessing) thời gian thực và so sánh kết quả dự đoán giữa 2 mô hình



