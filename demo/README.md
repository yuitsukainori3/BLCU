# P2 Demo（事件提取）

这是 [docs/P2_系统实现流程.md](../docs/P2_系统实现流程.md) 第 1 步的**可运行样例**：
一段视频 → 跟踪人 → 判定 → 事件清单 + 抓拍图 + 静态网页。

## 从 clone 到跑起来（新机器必看）

```powershell
# 1) 装依赖（Python 3.11；有显卡的按 pytorch 官网选 CUDA 版本）
pip install -r requirements.txt

# 2) 拉模型权重（本仓库用 Git LFS 存 artifacts/）
git lfs install
git lfs pull
# 拉完确认不是 130 字节的指针文件：
#   artifacts/weights/helmet_v0.1.0.pt 应该在 20MB 左右

# 3) 人体检测模型（COCO yolo11s.pt）第一次用会自动下载；
#    没网就把 yolo11s.pt 放到 ultralytics-8.3.163/ultralytics-8.3.163/ 下

# 4) 导入示例事件并启动服务
python scripts\import_events.py --reset
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000/>。

页面：

| 页面 | 地址 |
|---|---|
| 事件中心 | `/` |
| 实时监控 | `/live.html` |
| 统计 | `/stats.html` |
| **工地范围（ROI）** | `/roi.html` —— 在画面上点出工地多边形，只报区域内的人；只适合固定机位 |

**实时页不需要自己准备视频**：仓库里带了 `demo/sample/moira_8s_540p.mp4`（8 秒、960×540、含裸头），
服务发现环境变量 `P2_LIVE_VIDEO` 指向的文件不存在时会自动用它。
想换成自己的视频：`set P2_LIVE_VIDEO=D:\xxx.mp4` 再启动。

### 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `ModuleNotFoundError: ultralytics` | 没装依赖，或没 `pip install -r requirements.txt` |
| `ModuleNotFoundError: lap` | ByteTrack 需要它：`pip install lap`（装不上见下方说明） |
| 权重只有 130 字节 | 还是 LFS 指针：`git lfs pull` |
| 实时页一直 "warming up" | 首次加载模型约 20—30 秒；超过 1 分钟看控制台报错 |
| `pip install` 报 `Permission denied` | 临时目录权限问题：`$env:TMP="C:\pip-temp"; $env:TEMP=$env:TMP` 后重试 |

## 里面有什么

```
demo/p2_demo/
├─ events.json     事件清单（含耗时、轨迹数、每条事件的起止帧/秒/抓拍/状态）
├─ captures/       每条事件一张抓拍（person 框外扩 25%）
└─ index.html      事件卡片网页，双击即可打开（不依赖服务器）
```

## 怎么复现

```powershell
python scripts\p2_events.py --video "F:\qq\public_stock\Commons_Moira_Close_construction_workers_720p_CC-BY-SA-4.0.webm" `
    --start 512 --end 540 --out demo\p2_demo --camera moira
```

## 这次跑出来的结果

| 项 | 数值 |
|---|---|
| 片段 | Moira 512—540 秒（28 秒，839 帧） |
| 跟踪器 | **ByteTrack**（`lap 0.5.14` 已装） |
| 跟踪到的人 | 37（简易 IoU 跟踪器同一片段是 48，说明 ByteTrack 合并得更好） |
| 事件 | 8 条 |
| 耗时 | 54.4 ms/帧（约 18 fps） |

## 判定参数（写死）

| 参数 | 值 |
|---|---|
| 判定窗口 | 15 帧 |
| 违规比例 | ≥60% |
| 同人冷却 | 30 秒 |
| 最小人体高度 | 画面高度的 8%（过滤远处的杂物） |
| 抓拍外扩 | person 框 25% |

## 跟踪器：ByteTrack

默认用 `ultralytics` 的 ByteTrack（`--tracker auto`）。它依赖 `lap` 包，**本机已装**（`lap 0.5.14`）。

在其他机器上装的时候，如果 `pip install lap` 报 `Permission denied`，是临时目录的权限问题，改一下临时目录即可：

```powershell
$env:TMP="C:\pip-temp"; $env:TEMP=$env:TMP   # 换一个普通目录（先建好）
python -m pip install lap --no-cache-dir
```

没装 `lap` 时脚本会自动退回内置的 `SimpleTracker`（贪心 IoU 匹配），并在启动时打印"跟踪器：SimpleTracker"——能跑，但轨迹容易断。

## 已知限制（别当成最终效果）

1. **事件里有误报**：模型在真实视频上召回只有 ~55%、误检 0.28/帧，所以 demo 只能证明**链路通**，
   不能证明**准**。抓拍图可以人工核对哪条是误报。
2. 抓拍图大小随人远近变化（远处的人只有 100 px 宽），这是正常的。
3. 冷却按 track 计算，同一个人走开再回来会算新轨迹（可能再报一次）。

## 下一步（对应 P2 第 2、3 步）

- 把 `events.json` 换成 SQLite 表；  ✅ **已完成**（`app/db.py` + `scripts/import_events.py`）
- 用 FastAPI 提供 `/events`、`/events/{id}/status`； ✅ **已完成**（`app/api.py`）
- 把 `index.html` 换成动态页面（轮询接口、能标记"已处理/误报"） ✅ **已完成**（`app/static/index.html`）

## 接口版怎么跑

```powershell
# 1) 事件导入数据库
python scripts\import_events.py --json demo\p2_demo\events.json --db demo\p2_demo\app.db --reset

# 2) 启动服务（仓库根目录）
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

# 3) 浏览器打开
#    http://127.0.0.1:8000/           事件中心
#    http://127.0.0.1:8000/live.html  实时监控（视频流 + 新事件）
#    http://127.0.0.1:8000/stats.html 统计
```

实时页的视频来自后台线程：从 `P2_LIVE_START`（默认 505 秒）开始循环播放 `P2_LIVE_LEN`（默认 45 秒）的片段，
该片段含裸头，所以几秒内就能看到事件。首次打开约有 20—30 秒预热（加载模型 + 初始化跟踪器），页面会显示"warming up"。

自测过的接口：

| 接口 | 结果 |
|---|---|
| `GET /api/health` | 200，返回库路径与事件数 |
| `GET /api/events?limit=3` | 200，按 id 倒序 |
| `POST /api/events/1/status {"status":"handled"}` | 200，落库生效 |
| `GET /api/stats` | 200，按天+摄像头聚合 |
| `GET /captures/0001.jpg` | 200，7561 字节 |
| `GET /` | 200，5032 字节，含事件中心页面 |
