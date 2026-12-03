# Thiết kế: chuyển phần nghẽn CPU của server NN sang Rust

Ngày: 2026-12-03 · Trạng thái: chờ duyệt

## Mục đích

Server NN (`ai-server/`) đang nghẽn ở CPU. Phần chậm là luật cờ và cây MCTS viết bằng Python thuần: sinh nước đi, tạo node, chọn lá (PUCT), lan truyền ngược, mã hóa bàn cờ và các kiểm tra chiến thuật. GPU không phải chỗ nghẽn. Theo `CLAUDE.md`, tăng batch MCTS lên 32/64 gần như không giúp gì.

Người dùng muốn chuyển sang Rust để gỡ chỗ nghẽn này. Cách được chọn (A): chỉ phần CPU sang Rust, PyTorch giữ nguyên.

## Mục tiêu

- `/analyze` chạy được **nhiều mô phỏng MCTS hơn** trong cùng thời gian (0,9 s của app). Self-play và học từ ván cờ cũng nhanh hơn.
- Kết quả **giống hệt về luật**: cùng tập nước đi hợp lệ, cùng FEN, cùng mã hóa 18×8×8, cùng điểm đánh giá chiến thuật.
- Model hiện tại (468.305 bước, 64% trước JS) **dùng tiếp được ngay**, không phải học lại.

## Không làm

- Không đổi phần huấn luyện, CUDA Graphs, checkpoint `.pt`, replay buffer, API HTTP (`server.py`), app web, engine JS hay Electron.
- Không đổi thuật toán: cùng PUCT (c_puct 1,6), virtual loss, trộn NN/chiến thuật (`nn_blend_weight`), Dirichlet 0,3/0,25, tái dùng cây, cùng quy tắc xếp hạng nước đi ở gốc.
- Không đưa engine JS trong trình duyệt sang Rust/WASM.

## Phản mục tiêu (coi là thất bại dù chạy được)

- NN chơi **yếu đi**: đấu thử 50 ván với JS tụt rõ dưới 55%.
- Sai luật ở bất kỳ thế cờ nào (perft lệch, nhập thành, bắt tốt qua đường, phong cấp).
- App hoặc exe hỏng trên máy người dùng vì thiếu file Rust.
- Làm hỏng model thật hoặc replay buffer trong `%APPDATA%\TroLyCoVua\ai-data`.

## Các cách đã xét

| Cách | Đánh đổi | Kết quả |
|---|---|---|
| **A. Module Rust cho Python (PyO3), PyTorch giữ nguyên** | Tăng tốc đúng chỗ nghẽn, giữ model và huấn luyện, kiểm tra được bằng test có sẵn. Vẫn cần Python và torch. | **Người dùng chọn** |
| B. Cả server NN bằng Rust (tch-rs/libtorch) | Bỏ được Python, nhưng phải viết lại huấn luyện (BF16, optimizer, CUDA Graphs), chuyển đổi checkpoint, tải libtorch vài GB. Có rủi ro làm hỏng model. | Không chọn. Có thể làm sau, trên nền A |
| C. Viết lại toàn bộ (Tauri và giao diện) | Khoảng 11.500 dòng, phần lớn không nằm ở chỗ nghẽn | Không chọn |

## Thiết kế

### Crate `chess-core/` (gốc dự án)

Crate Rust tên `chess_core`, kiểu `cdylib`, dùng PyO3 với `abi3-py38`. Kết quả là một file `chess_core.pyd`, dùng được cho mọi Python 3.8 trở lên trên Windows x64. Script build chép file này vào `ai-server/chess_core.pyd`.

Đặt crate ở gốc dự án, **không** đặt trong `ai-server/`: electron-builder chép cả `ai-server/**`, nên sẽ kéo theo mã nguồn và thư mục `target/` (hàng trăm MB). Exe chỉ cần mang theo file `.pyd`.

Thư viện phụ thuộc: `pyo3`, `numpy` (rust-numpy, trao đổi mảng không cần sao chép), `rand`, `rand_distr` (Gamma cho Dirichlet).

### Phần chuyển sang Rust

1. **Luật cờ**, tương đương `chess_logic.Board`:
   - FEN đọc/ghi, nước đi hợp lệ (cùng quy tắc ghim, vua và bắt tốt qua đường), `push`, `in_check`, `game_status`, `move_to_san`, `evaluate_material_tactical` (cùng bảng PST, cặp tượng, tempo).
   - Bàn cờ là mảng 64 ô, chỉ số a1=0 như bản Python. Thêm Zobrist hash làm khóa cache thay cho chuỗi.
2. **Mã hóa** `boards_to_tensor`: ghi thẳng mảng numpy float32 (B,18,8,8). Python bọc thành tensor bằng `torch.from_numpy`.
3. **Cây MCTS** (`_MCTSNode`, `_select_leaves`, `_backprop`, `_expand_nodes_batch`, vòng lặp của `_run_mcts_multi`, `_extract_pv`, tái dùng gốc, Dirichlet):
   - Node lưu trong một mảng (arena) theo chỉ số, không dùng object Python.
   - Bàn cờ con tạo lười như hiện tại.
   - Cache đánh giá NN theo Zobrist, giới hạn 20.000 mục.
4. **Kiểm tra chiến thuật** `_has_mate_in_1`, `_is_forced_mate_in_2`, `_quiescence_cp`, `_mvv_lva_key`, `_tactical_move_prior_score`, có hạn chót thời gian.

### Phần ở lại Python

`nn_model.py` vẫn giữ model, `_infer` (CUDA Graphs), huấn luyện, checkpoint, khóa ưu tiên, self-play nhiều tiến trình và định dạng JSON trả về.

Mỗi vòng tìm kiếm chạy như sau:
1. Rust chọn lá cho mọi cây, trả về mảng đầu vào đã mã hóa (chỉ các lá cần đánh giá) và số lượng.
2. Python chạy `_infer` (đệm batch lên bội số 16 như cũ), đưa logits (B,4096) và WDL (B,3) dạng float32 về Rust.
3. Rust lấy softmax trên các nước hợp lệ, trộn với điểm chiến thuật, mở rộng node, ghi cache rồi lan truyền ngược.

Khi trọng số thay đổi (sau mỗi lượt học), Python gọi xóa cache như hiện tại. `nn_blend_weight` do Python tính rồi truyền vào mỗi lần tìm kiếm.

`analyze_position` vẫn giữ cấu trúc hiện tại, nhưng lấy dữ liệu con của gốc (nước đi, lượt thăm, Q, D, prior, cờ chiếu/chiếu hết) từ đối tượng cây Rust. Các bước kiểm tra mate-in-2, blunder và quiescence gọi hàm Rust. Self-play (`_selfplay_game_stream`) dùng cùng đối tượng cây, bốc nước theo lượt thăm và lấy `pi` từ Rust.

`chess_logic.py` giữ lại làm **chuẩn đối chiếu trong test**. Code chạy thật dùng `chess_core`.

### Build và công cụ

- Cài Rust bằng rustup, dùng toolchain `stable-x86_64-pc-windows-gnu`. Liên kết bằng gcc/dlltool của MSYS2 có sẵn trên máy, không cần cài Visual Studio Build Tools (vài GB).
- PyO3 có tính năng `generate-import-lib` để tạo thư viện liên kết Python cho target GNU.
- Lệnh build mới `npm run build:core`: `cargo build --release` rồi chép `.pyd` vào `ai-server/`. `build:exe` chạy `build:core` trước.
- Nếu hướng GNU không chạy được với Python bản MSVC, chuyển sang MSVC Build Tools (cần hỏi người dùng vì cài lớn).

### Kiểm tra

1. **Rust** (`cargo test`): perft các thế chuẩn (vị trí đầu, Kiwipete, thế 3–6) khớp số đã biết.
2. **Đối chiếu với Python** (test mới trong `tests/nn_backend.test.py`): khoảng 2.000 thế cờ lấy từ PGN Lichess và ván ngẫu nhiên. Rust và `chess_logic.py` phải khớp ở tập nước đi, FEN sau mỗi nước, SAN, `game_status`, điểm chiến thuật và tensor mã hóa.
3. **MCTS**: các test MCTS/analyze/self-play hiện có phải qua. Thêm test: tổng lượt thăm bằng số mô phỏng, virtual loss trả về 0 sau mỗi vòng, tái dùng cây giữ đúng lượt thăm, mate-in-1 và mate-in-2 tìm ra đúng nước.
4. **Tốc độ**: đo số mô phỏng mỗi lần `/analyze` 900 ms trên 20 thế cờ, trước và sau. Báo đúng số đo được, không đặt trước con số kỳ vọng.
5. **Sức mạnh**: đấu thử 50 ván NN với JS (`--arena-only --arena-games 50`). Kết quả mong đợi bằng hoặc tốt hơn 64%. Lượt đấu này ghi đè cổng NN, nên chỉ chạy sau khi các test trên đã qua.
6. **App**: chạy `npm run desktop` để xác nhận server khởi động và gợi ý nước.

### An toàn dữ liệu

- Mọi test dùng thư mục dữ liệu tạm.
- Đấu thử với model thật chỉ ghi `metadata.arena`, như các lượt trước. Sao lưu `chess_nn.pt` trước khi đấu thử.

## Phần để người build quyết

- Cách chia module trong crate và tên hàm nội bộ.
- Cách biểu diễn nước đi (u16 hoặc struct) và cách sinh nước (mailbox hay bitboard), miễn kết quả khớp Python.
- Có nhả GIL trong lúc Rust chạy hay không.

## Các quyết định Claude tự đưa ra (người dùng nên xem lại)

- Không giữ đường lùi dùng Python thuần nếu thiếu `.pyd`: exe luôn mang theo file này, và giữ hai bản MCTS sẽ phải bảo trì gấp đôi.
- Dùng toolchain GNU để khỏi phải cài Visual Studio.
- Thư mục dự án không phải git repo, nên bản thiết kế này không được commit.
- Exe cần build lại để mang theo `.pyd`. Khi build lại, exe cũng nhận các thay đổi tool gần đây.
