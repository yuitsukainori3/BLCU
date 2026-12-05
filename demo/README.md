# P2 Demo（事件提取）

这是 [docs/P2_系统实现流程.md](../docs/P2_系统实现流程.md) 第 1 步的**可运行样例**：
一段视频 → 跟踪人 → 判定 → 事件清单 + 抓拍图 + 静态网页。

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

- 把 `events.json` 换成 SQLite 表；
- 用 FastAPI 提供 `/events`、`/events/{id}/status`；
- 把 `index.html` 换成动态页面（轮询接口、能标记"已处理/误报"）。
