# LAB 1: Phân Tích Thành Phần Chính (PCA) & Gom Cụm K-Means Trên Dữ Liệu Iris

---

## Overview & Highlights (Tóm Tắt Nhanh Kết Quả)

* **Trạng thái dữ liệu:** Tập dữ liệu Iris (150 mẫu, 4 đặc trưng) sạch 100% (**0** giá trị khuyết thiếu), đã được chuẩn hóa đồng bộ về phân phối chuẩn ($\mu = 0, \sigma = 1$).
* **EDA & Đa cộng tuyến:** Phát hiện sự tương quan cực kỳ mạnh giữa các đặc trưng hình thái (đặc biệt giữa `petal width` và `petal length` đạt **$0.9629$**), tạo tiền đề bắt buộc phải giảm chiều dữ liệu.
* **Hiệu quả nén của PCA:** Giảm chiều từ 4 đặc trưng gốc xuống còn **2 thành phần chính (PC1 & PC2)** nhưng vẫn giữ lại được tới **$95.81\%$** lượng phương sai gốc (riêng PC1 đã chiếm $72.96\%$).
* **Cấu hình gom cụm tối ưu:** Phối hợp giữa phương pháp Elbow và chỉ số Silhouette đồng thuận chọn số cụm tối ưu nhất là **$K = 3$** (khớp hoàn toàn với 3 loài hoa Iris thực tế).
* **PCA lọc nhiễu cho K-Means:** Gom cụm trên không gian PCA 2D (`X_pca`) vượt trội rõ rệt so với không gian gốc 4D (`X_scaled`) tại cấu hình tối ưu $K=3$:
  * **Silhouette Score (Độ tách cụm):** Tăng từ **$0.4599$** lên **$0.5092$** (cụm chặt chẽ hơn).
  * **Davies-Bouldin Score (Độ phân tách):** Giảm mạnh từ **$0.8336$** xuống **$0.7099$** (biên cụm sắc nét hơn).
  * **WCSS (Khoảng cách nội cụm):** Giảm từ **$139.82$** xuống **$115.02$** (tối ưu hóa khoảng cách tốt hơn).

---

## 1. Khởi Tạo & Cấu Hình Môi Trường

Chúng ta sử dụng các thư viện bổ trợ cốt lõi cho Khoa học dữ liệu bao gồm `numpy`, `pandas`, `matplotlib`, và `seaborn`. Đồng thời, tích hợp các thuật toán chuẩn hóa, giảm chiều và gom cụm từ `scikit-learn` (`StandardScaler`, `PCA`, `KMeans`, `silhouette_score`, `davies_bouldin_score`).

---

## 2. Tải, Kiểm Tra & Chuẩn Hóa Dữ Liệu Ban Đầu

Tập dữ liệu hoa Iris (gồm 150 mẫu, 4 đặc trưng hình thái học) được tải trực tiếp vào bộ nhớ.

* **Tính toàn vẹn của dữ liệu:** Kết quả kiểm tra xác nhận số lượng giá trị khuyết thiếu (`missing values`) bằng **0**. Tập dữ liệu hoàn toàn sạch, đảm bảo tính nhất quán mà không cần áp dụng các kỹ thuật xử lý dữ liệu khuyết.
* **Chuẩn hóa đặc trưng (Feature Scaling):** Áp dụng `StandardScaler` để đưa các đặc trưng về phân phối chuẩn có trung bình bằng 0 ($\mu = 0$) và độ lệch chuẩn bằng 1 ($\sigma = 1$). Việc chuẩn hóa là bắt buộc nhằm loại bỏ sự chênh lệch thang đo giữa các đặc trưng, tránh sai lệch cho các thuật toán nhạy cảm với khoảng cách phía sau.

---

## 3. Phân Tích Khám Phá Dữ Liệu (EDA) & Đa Cộng Tuyến

Để đánh giá độ tương quan tuyến tính giữa các đặc trưng, ma trận tương quan Pearson được tính toán và trực quan hóa:

![Ma trận tương quan Pearson](../src/W1-2/correlation_heatmap.png)

**Các cặp đặc trưng có tương quan cực kỳ mạnh ($|r| \ge 0.7$):**
* `petal length` vs `sepal length`: **$0.8718$**
* `petal width` vs `sepal length`: **$0.8179$**
* `petal width` vs `petal length`: **$0.9629$**

**Nhận xét:** Sự tương quan rất mạnh giữa các chiều dài/chiều rộng của cánh hoa và lá đài là dấu hiệu rõ nét của hiện tượng **đa cộng tuyến**. Điều này cho thấy dữ liệu gốc chứa nhiều thông tin dư thừa, củng cố mạnh mẽ lý do cần áp dụng thuật toán giảm chiều (PCA) để nén không gian đặc trưng.

---

## 4. Phân Tích Thành Phần Chính (PCA) & Biểu Đồ Scree Plot

Chúng ta thực hiện PCA trên không gian dữ liệu đã được chuẩn hóa để nén và giảm số lượng đặc trưng:

![Biểu đồ Scree Plot](../src/W1-2/pca_scree_plot.png)

**Phân tích định lượng từ biểu đồ Scree Plot:**
* **Khả năng bảo toàn thông tin:** Thuật toán xác định chỉ cần giữ lại **2 thành phần chính đầu tiên (PC1 & PC2)** là đã bảo toàn được tới **$95.81\%$** tổng lượng phương sai gốc (trong đó riêng PC1 chiếm $72.96\%$, PC2 đóng góp $22.85\%$).
* **Đánh giá ngưỡng tối ưu:** Đường tích lũy phương sai (màu đỏ) vượt xa ngưỡng tham chiếu mục tiêu 80% chỉ ngay tại thành phần chính thứ 2. Các thành phần PC3 và PC4 chỉ đóng góp lượng phương sai cực kỳ thấp, chứng tỏ chúng chủ yếu chứa nhiễu.
* **Kết quả giảm chiều:** Trích xuất thành công tập dữ liệu mới `X_pca` với kích thước giản lược tối ưu **(150x2)**, cho phép trực quan hóa dữ liệu hiệu quả trên mặt phẳng 2D.

---

## 5. Thử Nghiệm Gom Cụm K-Means & So Sánh Chỉ Số Chất Lượng

Chúng ta tiến hành thực nghiệm thuật toán gom cụm **K-Means** với số cụm quét rộng $K \in [2, 8]$ song song trên cả không gian gốc chuẩn hóa (`X_scaled`) và không gian giảm chiều (`X_pca`):

![Đồ thị Elbow và Silhouette](../src/W1-2/kmeans_elbow_silhouette.png)

**Bảng so sánh chi tiết các chỉ số chất lượng cụm:**

| K | Orig WCSS | Orig Silhouette | Orig DB | PCA WCSS | PCA Silhouette | PCA DB |
|---|-----------|-----------------|---------|----------|----------------|--------|
| 2 | 222.36    | 0.5818          | 0.5933  | 197.40   | **0.6145**     | 0.5440 |
| **3** | **139.82**| **0.4599**      | **0.8336**| **115.02**| **0.5092**     | **0.7099**|
| 4 | 114.09    | 0.3869          | 0.8698  | 89.34    | 0.4409         | 0.7546 |

**Phân tích kết quả gom cụm:**
* **Phương pháp Elbow (WCSS):** Cả hai không gian dữ liệu đều xuất hiện điểm gãy (Elbow Point) rõ rệt nhất tại **$K = 3$**. Kể từ giá trị này, tốc độ suy giảm WCSS bắt đầu chậm lại đáng kể.
* **Chỉ số Silhouette:** silhouette score đạt giá trị cực đại tại $K = 2$, tuy nhiên tại **$K = 3$**, chỉ số này vẫn duy trì ở mức rất cao và ổn định (đặc biệt vượt trội trên không gian PCA với $\approx 0.51$). Sự đồng thuận giữa Elbow và Silhouette củng cố mạnh mẽ quyết định chọn **$K = 3$** làm số cụm tối ưu, trùng khớp 100% với 3 phân lớp thực tế của hoa Iris.
* **Sự vượt trội của không gian PCA:** Tại cấu hình tối ưu $K=3$, các chỉ số trên không gian PCA đều vượt trội hơn hẳn dữ liệu gốc (Silhouette tăng từ **$0.46$** lên **$0.51$**, DB Score giảm mạnh từ **$0.83$** xuống **$0.71$**). Điều này khẳng định PCA đóng vai trò như một bộ lọc nhiễu, loại bỏ các đặc trưng đa cộng tuyến để K-Means phân tách biên cụm sắc nét hơn.

---

## 6. Trực Quan Hóa Biên Quyết Định (Decision Boundaries)

Chúng ta dựng bản đồ biên quyết định (`Decision Boundaries`) bằng kỹ thuật lưới màu (`contourf`) để so sánh trực quan cách thức phân hoạch không gian cụm:

![Decision Boundaries so sánh](../src/W1-2/decision_boundaries.png)

**So sánh nhanh hai kịch bản trực quan:**
* **Scenario 1 (K-Means trên dữ liệu gốc 4D rồi chiếu xuống 2D):** Ranh giới giữa các cụm có độ lệch nhẹ ở các vùng giáp ranh (nhất là cụm đỏ và xám). Điều này là do thuật toán thực chất đang tối ưu khoảng cách trên cả 4 đặc trưng gốc, việc vẽ trên 2D chỉ là phép chiếu ánh xạ nên biên quyết định không thể phẳng hoàn hảo.
* **Scenario 2 (K-Means trực tiếp trên dữ liệu PCA 2D):** Do được huấn luyện trực tiếp trên không gian 2D của PCA, các biên quyết định phân tách không gian hiển thị cực kỳ mượt mà, tạo thành các đa giác Voronoi (Voronoi cells) phẳng lỳ, đối xứng hoàn hảo. Các mẫu dữ liệu phân bố tập trung rất chuẩn quanh các tâm cụm (dấu `X` màu đỏ).

---

## 7. Đúc Kết Bài Học Cốt Lõi

1. **Chuẩn hóa dữ liệu là bắt buộc:** K-Means và PCA hoạt động hoàn toàn dựa trên khoảng cách (Euclidean). Nếu không chuẩn hóa, các biến có thang đo lớn hơn sẽ lấn át hoàn toàn các biến khác, làm sai lệch kết quả phân cụm.
2. **PCA cực kỳ hiệu quả khi có đa cộng tuyến:** Khi các đặc trưng tương quan mạnh, PCA là giải pháp nén dữ liệu hoàn hảo – vừa giúp vẽ được biểu đồ 2D để quan sát, vừa giữ lại được tới **95.81%** thông tin gốc.
3. **K=3 là con số tối ưu:** Việc kết hợp cả hai phương pháp định lượng (Elbow và Silhouette) chỉ ra $K=3$ là số cụm tối ưu nhất, khớp hoàn toàn với bản chất tự nhiên của tập dữ liệu Iris.
4. **PCA giúp lọc nhiễu cho K-Means:** Gom cụm trên không gian PCA mang lại chỉ số Silhouette tốt hơn và Davies-Bouldin thấp hơn dữ liệu gốc, chứng minh hiệu năng lọc bỏ thông tin dư thừa của PCA.
5. **Sự khác biệt về biên quyết định:** Huấn luyện trực tiếp trên không gian PCA 2D mang lại ranh giới phân hoạch phẳng, mượt và đối xứng tối ưu hơn hẳn so với việc chiếu ngược từ không gian 4D.
