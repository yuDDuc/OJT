# 🚀 OJT Data Science & Machine Learning Internship

Chào mừng bạn đến với Repository quản lý và lưu trữ toàn bộ các bài Lab thực hành, nghiên cứu trong kỳ thực tập OJT chuyên ngành Khoa học dữ liệu và Học máy.

---

## 📂 Cấu trúc thư mục (Folder Structure)

Dự án được quy hoạch khoa học và module hóa theo từng tuần để dễ dàng quản lý, kiểm soát mã nguồn và tài nguyên:

```text
OJT/
├── README.md                      # Overview & Giới thiệu tổng quan kỳ OJT
├── .gitignore                     # Bỏ qua các file rác jupyter, ảo hóa .venv
├── src/                           # Thư mục lưu trữ hình ảnh & tài nguyên dùng chung
│   └── W1-2/                      # Ảnh minh họa (plots, charts) của Week 1-2
└── Week 1 - 2/                    # LAB 1: PCA & K-Means Clustering
    ├── Week1-2_Dinh_Dang_Markdown.ipynb  # File Lab
    └── README.md                  # Báo cáo kết quả Lab chi tiết cho Week 1-2
```

---

## 📅 Lộ trình thực hành & Nghiên cứu (OJT Timeline)

### 📌 [Week 1 - 2] Phân Tích Thành Phần Chính (PCA) & Gom Cụm K-Means
* **Mô tả:** Thực hành tiền xử lý, kiểm tra đa cộng tuyến, giảm chiều dữ liệu từ 4D xuống 2D bằng PCA và tiến hành thử nghiệm gom cụm K-Means trên tập dữ liệu hoa Iris.
* **Kết quả cốt lõi:**
  * Giảm 50% số chiều nhưng bảo toàn **95.81%** lượng phương sai giải thích gốc.
  * Phối hợp Elbow & Silhouette xác định **$K=3$** là số cụm tối ưu nhất.
  * PCA hoạt động như một bộ lọc nhiễu, tăng Silhouette Score từ **$0.46$** lên **$0.51$**.
* **Chi tiết bài Lab:** Xem báo cáo đầy đủ tại [Week 1 - 2 README](file:///d:/Vibe-Coding/OJT/Week%201%20-%202/README.md).

---