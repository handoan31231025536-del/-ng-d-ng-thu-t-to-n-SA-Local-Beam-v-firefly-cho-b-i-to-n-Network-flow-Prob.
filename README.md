# Luồng cực đại: SA + Local Beam và thuật toán Đom đóm

Đề tài cuối kỳ môn Trí tuệ nhân tạo. Chương trình Python giải bài toán luồng cực đại
(maximum network flow) bằng hai thuật toán tìm kiếm, SA + Local Beam (dựng trên thư viện
`simpleai`) và thuật toán Đom đóm (Firefly), rồi chấm cả hai bằng Edmonds-Karp, thuật toán
luôn cho đáp án đúng.

## Thành viên và phân công

| Thành viên | GitHub | Nhiệm vụ |
|---|---|---|
| Đoàn Minh Hân | [@handoan31231025536-del](https://github.com/handoan31231025536-del) | Viết code (toàn bộ các file `.py`), làm slide, thuyết trình |
| Nguyễn Ngọc Như Ý | [@TEN_GITHUB_Y](https://github.com/TEN_GITHUB_Y) | Nghiên cứu đề tài (bài toán luồng cực đại; SA, Local Beam, Đom đóm, Edmonds-Karp), làm slide, thuyết trình |

Phân công trong bài thuyết trình:

| Phần | Người trình bày |
|---|---|
| Mở đầu, Bài toán | Nguyễn Ngọc Như Ý |
| Dữ liệu, Biểu diễn, SA + Local Beam, Giao diện | Đoàn Minh Hân |
| Đom đóm, So sánh, Kết luận | Nguyễn Ngọc Như Ý |

## Bài toán

Cho một đồ thị có hướng, mỗi cạnh có một sức chứa. Đẩy được nhiều nhất bao nhiêu đơn vị từ
đỉnh nguồn s (đỉnh 0) đến đỉnh đích t (đỉnh n−1), sao cho không cạnh nào vượt sức chứa.
Bài toán không xét chi phí.

## Cài đặt và chạy

Cần Python 3.10 trở lên.

```
python -m pip install -r requirements.txt
python main.py        # mở giao diện
python demo_cli.py    # chạy bản dòng lệnh
```

## Các file (đọc theo thứ tự này)

| # | File | Nội dung |
|---|---|---|
| 1 | `models.py` | `Network` (đồ thị) và `Result` (kết quả một lần chạy) |
| 2 | `generator.py` | sinh đồ thị ngẫu nhiên: một chuỗi s → … → t, rồi thêm cạnh ngẫu nhiên |
| 3 | `exact.py` | Edmonds-Karp: BFS tìm đường còn chỗ, gửi bằng nút thắt, lặp đến khi hết đường |
| 4 | `paths.py` | danh sách đường ứng viên từ s đến t (A* và trọng số ngẫu nhiên) |
| 5 | `problem.py` | phương án `alloc`, hàm điểm, láng giềng, hàm `decode` |
| 6 | `sa_beam.py` | SA + Local Beam, dựng trên thư viện `simpleai` |
| 6b | `sa_beam_scratch.py` | cùng thuật toán, viết tay hoàn toàn (để đối chiếu) |
| 7 | `firefly.py` | thuật toán Đom đóm |
| 8 | `benchmark.py` | chạy lặp nhiều lần, đo sai số và tỉ lệ đạt cực đại |
| 9 | `gui.py`, `main.py` | giao diện PySide6 (không chứa logic thuật toán) |

## Ý tưởng chính

- Phương án = `alloc`: số đơn vị gửi trên mỗi đường ứng viên.
- Hàm điểm (càng thấp càng tốt) = 2 × quá tải − tổng luồng.
- Láng giềng = chuyển đơn vị giữa hai đường, thêm vào một đường, hoặc bớt khỏi một đường.
- Vị trí một con đom đóm = một số trong [0, 1] cho mỗi đường; `decode` phục vụ các đường
  theo thứ hạng và không bao giờ vượt sức chứa còn lại, nên phương án luôn hợp lệ.

## Cách dùng simpleai (sa_beam.py)

`simpleai` có `beam` và `simulated_annealing` riêng nhưng không có bản kết hợp. Cả hai đều
gọi cùng vòng lặp `simpleai.search.local._local_search(problem, expander)`, nên nhóm viết
hàm mở rộng riêng và cắm vào đó:

    thư viện : SearchProblem, nút tìm kiếm, hàng đợi beam, vòng lặp chính
    nhóm viết: MaxFlowSearch (bài toán), sa_beam_expander (bộ lọc SA + bể chung)

## Kết quả thí nghiệm

4 đồ thị ngẫu nhiên (6, 10, 15, 20 đỉnh), mỗi thuật toán chạy 10 lần trên mỗi đồ thị.

| Đồ thị | Cực đại | SA + Local Beam đạt | Đom đóm đạt | SA (giây/lượt) | Đom đóm (giây/lượt) |
|---|---|---|---|---|---|
| 6 đỉnh, 12 cạnh | 3 | 10/10 | 10/10 | 0,44 | 0,43 |
| 10 đỉnh, 30 cạnh | 10 | 10/10 | 10/10 | 0,52 | 1,31 |
| 15 đỉnh, 60 cạnh | 26 | 8/10 | 10/10 | 0,66 | 3,04 |
| 20 đỉnh, 90 cạnh | 14 | 10/10 | 10/10 | 0,86 | 3,60 |

Edmonds-Karp cần chưa đến 0,0002 giây trên cả 4 đồ thị.
