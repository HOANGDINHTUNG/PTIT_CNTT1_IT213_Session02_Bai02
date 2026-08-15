# Bài 2: Tính toán — Cơ chế Tokenization & Context Window

## 1. Khái niệm Tokenization và Đặc thù xử lý Tiếng Việt

### 1.1 Tokenization là gì?

**Tokenization (Mã hóa từ vựng)** là quá trình chia nhỏ một đoạn văn bản thô (raw text) thành các đơn vị nhỏ hơn gọi là "token". Các token này có thể là một từ, một phần của từ (sub-word/âm tiết), hoặc thậm chí là các ký tự riêng lẻ, cùng với dấu câu.
Sau khi được chia nhỏ, các token này sẽ được ánh xạ thành các con số (ID) thông qua một từ điển (vocabulary) của mô hình ngôn ngữ để máy tính có thể hiểu, nhúng (embedding) và xử lý toán học. Các cơ chế phổ biến hiện nay như BPE (Byte-Pair Encoding) hoặc WordPiece thường ưu tiên chia cắt theo tần suất xuất hiện của cụm từ.

### 1.2 Tại sao Tiếng Việt "tốn" nhiều token hơn Tiếng Anh?

Trên các bộ Tokenizer phổ biến của các mô hình như Llama hay Qwen, một câu Tiếng Việt có cùng độ dài hoặc cùng ý nghĩa với Tiếng Anh thường sẽ sinh ra lượng token lớn hơn từ 1.5 đến 3 lần. Nguyên nhân bao gồm:

- **Dữ liệu huấn luyện Tokenizer nghiêng về Tiếng Anh:** Từ điển token (vocabulary) thường được xây dựng chủ yếu dựa trên kho dữ liệu Tiếng Anh. Trong Tiếng Anh, một từ phổ biến thường sẽ tương ứng trực tiếp với 1 token (ví dụ: "apple" = 1 token).
- **Điểm khác biệt của bảng mã tiếng Việt (Dấu câu và Ký tự đặc biệt):** Tiếng Việt sử dụng các dấu câu (diacritics) như ơ, ă, ư, và 5 thanh điệu (sắc, huyền, hỏi, ngã, nặng). Các tokenizer quốc tế thường không "thuộc" các ký tự có dấu này dưới dạng một token nguyên vẹn. Do đó, một từ tiếng Việt thường bị "băm" vụn thành các sub-word hoặc thậm chí phân rã tới mức độ Byte (byte-level BPE).
  - _Ví dụ:_ Chữ "nghiệp" thay vì là 1 token có thể bị tách thành `[ngh]`, `[iệ]`, `[p]`,... tiêu tốn tới 3-4 token.
- **Cấu trúc từ ghép:** Tiếng Việt là ngôn ngữ đơn lập, để diễn đạt một khái niệm thường dùng 2-3 chữ liền nhau (ví dụ: "cơ sở dữ liệu"). Mỗi chữ bị chặn bởi dấu cách lại tiếp tục bị tính riêng rẽ bởi Tokenizer, làm tăng tổng lượng token của văn bản gốc.

---

## 2. Phân tích lỗi tràn Context Window (Trường hợp 12,000 tokens gửi cho Qwen Context 8,192)

Khái niệm **Context Window** biểu thị số lượng token tối đa mà một mô hình ngôn ngữ (LLM) có thể "nạp" và "nhớ" đồng thời trong một lần xử lý (bao gồm cả giới hạn token của câu hỏi đầu vào (Prompt) và câu trả lời đầu ra (Completion)).

**Hiện tượng xảy ra khi gửi request 12,000 tokens:**
Với tài liệu dài 12,000 tokens mà Context Window mặc định của Ollama/Qwen chỉ là 8,192 tokens, hiện tượng **Tràn ngự cảnh (Context Overflow / Truncation)** sẽ xảy ra. Cụ thể có hai kịch bản dựa vào cấu hình của ứng dụng gọi tới:

1.  **Lỗi (Error out):** Ứng dụng client / Spring AI có thể trực tiếp trả về lỗi `Token limit exceeded` hoặc `Context Window Exceeded` (ví dụ từ chối thực hiện request).
2.  **Cắt gọt / Bỏ rơi ngữ cảnh (Truncation):** Máy chủ Ollama sẽ tự động "cắt bỏ" phần text dư thừa để vừa vặn vào cửa sổ 8,192 tokens. Thông thường, đoạn giữa hoặc đoạn đầu phần văn bản tài liệu sẽ bị cắt bỏ thẳng tay để nhường không gian cho phần System Prompt cuối cùng và nhường vài trăm token chừa lại cho quá trình Generate Output của Chatbot.

**Hậu quả đối với chất lượng tóm tắt:**

- **Mất mát thông tin nghiêm trọng:** Do bị cắt xén ngẫu nhiên, Chatbot sẽ không thể đọc được vế đầu hoặc vế cuối của tài liệu. Bản tóm tắt sẽ cực kỳ thiếu sót, sai lệch ý chính, không có kết luận kỹ thuật.
- **Ảo giác (Hallucination):** Vì thiếu hụt ngữ cảnh, LLM có thể tự động bịa ra thông tin phần còn thiếu để lấp đầy bản tóm tắt, cung cấp sai kiến thức cho sinh viên.

---

## 3. Các giải pháp kỹ thuật khắc phục

Để hoàn thành mục tiêu tóm tắt một tài liệu vượt quá Context Window, đây là 2 giải pháp kỹ thuật phổ biến và khả thi nhất:

### Giải pháp 1: Chia nhỏ văn bản và Map-Reduce (Bền vững, tiết kiệm RAM)

Thay vì gửi toàn bộ 12,000 token trong một lần, ứng dụng ở tầng mã nguồn (ví dụ: Java Spring AI) sẽ áp dụng quy trình chia nhỏ (Chunking):

- **Bước 1 - Chunking:** Cắt tài liệu 12,000 token thành 3 đoạn, mỗi đoạn không quá 4,000 token (đảm bảo xa giới hạn 8,192).
- **Bước 2 - Map (Tóm tắt từng phần):** Gửi 3 prompt yêu cầu AI tóm tắt riêng lẻ từng đoạn (Ví dụ: "Tóm tắt đoạn văn bản sau...").
- **Bước 3 - Reduce (Tổng hợp lại):** Nối 3 bản tóm tắt ngắn từ Bước 2 lại thành một đoạn văn bản khoảng 1,500 token, sau đó gọi LLM lần cuối sinh bản tóm tắt hoàn chỉnh (Final Summary) dựa trên những ý chính đó.
- **Ưu điểm:** Khắc phục triệt để giới hạn Context, không làm tiêu tốn thêm VRAM / CPU của hệ thống so với việc tăng Context Window.

### Giải pháp 2: Tăng Context Window (Cấu hình trên Ollama / Modelfile)

Mô hình Qwen2.5 trên thực tế hỗ trợ Context Window rất sâu (có phiên bản lên tới 32k hoặc 128k token), nhưng Ollama mặc định giới hạn mốc thấp (thường là 2,048 hoặc 8,192) để ngăn người dùng vô tình làm sập RAM/VRAM. Chúng ta có thể ghi đè giới hạn này.

- **Cách thức:**
  - Truyền thông số qua API request: Bổ sung tùy chọn `num_ctx: 16384` hoặc `32768` vào option params của request (với Spring AI là `OllamaOptions.builder().withNumCtx(16384).build()`).
  - Tạo Custom Modelfile cho Ollama:
  ```dockerfile
  FROM qwen2.5-coder:7b
  PARAMETER num_ctx 16384
  ```
- **Lưu ý quan trọng (Nhược điểm):** Phương pháp này phụ thuộc hoàn toàn vào cấu hình phần cứng (RAM/VRAM). Token Input càng lớn đòi hỏi hàm lượng bộ nhớ cấp phát theo cấp số nhân. Nếu VRAM của người dùng không chịu nổi kích thước 16,384 tokens, hệ thống có thể bị Out Of Memory (OOM) crash hoặc chạy chậm đi đáng kể bằng cách offload qua CPU.
