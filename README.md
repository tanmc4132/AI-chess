# AI-chess
It monitors the screen and automatically calculates the optimal move, with the ability to look 3,200 moves ahead for each individual move.

## Trợ Lý Cờ Vua (TroLyCoVua.exe)

Ứng dụng Windows đọc bàn cờ trên màn hình và gợi ý nước đi, giải thích bằng tiếng Việt.

File `TroLyCoVua.exe` chạy luôn, không cần cài đặt, và đã kèm sẵn mô hình AI (mạng nơ-ron) đã huấn luyện.
Lần mở đầu tiên, mô hình được chép vào `%APPDATA%\TroLyCoVua\ai-data`.

### Cần cài thêm để dùng AI mạnh (mạng nơ-ron)

Mạng nơ-ron chạy bằng Python và PyTorch, **không nằm trong file exe**. Nếu máy chưa có, ứng dụng vẫn chạy
nhưng chỉ gợi ý bằng engine JavaScript có sẵn, yếu hơn.

1. **Python 3.10 trở lên** (khuyên dùng 3.12): tải ở https://www.python.org/downloads/.
   Lúc cài, nhớ tích **"Add python.exe to PATH"**.
2. **PyTorch và NumPy**: mở Command Prompt và chạy một trong hai lệnh:
   - Máy có card **NVIDIA** (RTX 20xx trở lên, kể cả RTX 50xx), nhanh hơn nhiều:
     ```
     pip install torch numpy --index-url https://download.pytorch.org/whl/cu128
     ```
   - Máy **không có** card NVIDIA (chạy bằng CPU, chậm hơn, gợi ý có thể yếu hơn):
     ```
     pip install torch numpy
     ```
3. Kiểm tra: `python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available())"`.
   Máy có card NVIDIA phải in ra `True`.
4. Mở lại `TroLyCoVua.exe`.

Ghi chú:
- Chỉ chạy trên Windows 64-bit.
- Mô hình đã học nằm ở `%APPDATA%\TroLyCoVua\ai-data`. Xóa thư mục này thì lần mở sau sẽ chép lại bản kèm trong exe.
