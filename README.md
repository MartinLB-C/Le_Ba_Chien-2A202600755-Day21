# Lab 21 — LoRA Fine-tuning Experiment

**Sinh viên:** Lê Bá Chiến
**Mã SV:** 2A202600755
**Nền tảng thực thi:** Kaggle (GPU T4x2)

## 📌 Giới thiệu dự án

Đây là bài thực hành Lab 21 thuộc khóa học AICB-P2T3, tập trung vào việc Fine-tuning mô hình ngôn ngữ lớn (LLM) sử dụng phương pháp **LoRA** và **QLoRA (4-bit)**.

Mục tiêu chính của bài lab là thực hiện fine-tune trên một bộ dữ liệu tiếng Việt (Alpaca format), sau đó tiến hành **Rank Experiment** (thử nghiệm với các mức rank $r=8, 16, 64$) để phân tích sự đánh đổi (trade-off) giữa thời gian huấn luyện, dung lượng VRAM, và chất lượng đầu ra (Perplexity).

## 🛠️ Cấu hình & Môi trường

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`
- **Clean samples**: 200 (180 train / 20 eval)
- **Max sequence length**: 1024 (p95 = 564, giới hạn 1024)
- **Môi trường**: Kaggle (Tesla T4, 15.6 GB VRAM)
- **Tổng thời gian train 3 ranks**: ~ 11.15 phút

## 📊 Kết quả Thử nghiệm Rank (Rank Experiment Results)

Mô hình gốc (Base model) khi chưa fine-tune có **Eval loss = 1.8313** và **Perplexity = 6.24**.

Dưới đây là kết quả chi tiết sau khi fine-tune với 3 mức rank khác nhau:

| Rank | Alpha | Trainable Params | Train Time (min) | Peak VRAM (GB) | Eval Loss | Eval Perplexity |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 1.84M | ~3.67 | 7.20 | 1.5379 | 4.655 |
| **16** | **32** | **3.68M** | **~3.79** | **6.60** | **1.5079** | **4.517** |
| 64 | 128 | 14.74M | ~3.69 | 7.98 | 1.4771 | 4.380 |

## 💡 Kết luận & Phân tích (Trade-off Analysis)

Dựa trên bảng số liệu trên, ta thấy:
- **Rank 8**: Là lựa chọn rẻ nhất và dùng ít tham số nhất, nhưng mang lại chỉ số Perplexity kém nhất trong 3 rank.
- **Rank 64**: Cho ra Perplexity tốt nhất, nhưng phải đánh đổi bằng việc số lượng tham số huấn luyện tăng gấp 4 lần so với rank 16, đồng thời tiêu tốn VRAM cao nhất.
- **Rank 16 (Tối ưu nhất - Best ROI)**: Đây là mức rank cân bằng và mang lại tỷ suất hoàn vốn (ROI) tốt nhất trên T4. Nó cải thiện Perplexity một cách rõ rệt so với rank 8, nhưng lại nhẹ và tốn ít tài nguyên hơn hẳn so với rank 64.

**Khuyến nghị:** Đối với việc đưa lên môi trường thực tế (production) hoặc khi lặp lại thí nghiệm trên GPU giá rẻ, **Rank 16** nên là ưu tiên hàng đầu. Chỉ cân nhắc chuyển lên Rank 64 nếu quá trình đánh giá định tính (qualitative evaluation) thực sự cho thấy sự vượt trội đáng kể trên domain cụ thể.

## 📁 Cấu trúc thư mục

Toàn bộ tài nguyên, script và kết quả thực nghiệm được lưu ở cấu trúc sau:
- `notebooks/Lab21_LoRA_Finetuning_Kaggle_Optimized.ipynb`: File code hoàn chỉnh đã được tinh chỉnh để chạy mượt mà trên Kaggle.
- `lab21_artifacts/REPORT.md`: Báo cáo chi tiết.
- `lab21_artifacts/results/`: Chứa các file CSV (kết quả so sánh định tính, đánh giá base model) và biểu đồ (Loss curve).
- `lab21_artifacts/adapters/`: Chứa adapter weights của mô hình tốt nhất (r=16).

---
*Báo cáo được khởi tạo tự động từ quá trình chạy thực nghiệm trên Kaggle.*
