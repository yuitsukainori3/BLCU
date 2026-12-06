# 接口契约（API）

> 前端按这份文档开发（可先用 mock 包），后端按这份文档实现。
> **改接口必须同时改本文档**，并在群里说一声。
> 当前版本：v0.2（2026-12-05），对应 `app/api.py`。

## 通用约定

- Base URL：`http://127.0.0.1:8000`
- 编码：UTF-8；请求体 / 响应体均为 JSON
- 时间字段是字符串（`YYYY-MM-DD HH:MM:SS`）
- 错误格式：`{"detail": "说明"}`，HTTP 4xx/5xx
- 状态值固定三种：`open`（待处理）/ `handled`（已处理）/ `false_positive`（误报）

## 一、事件

### `GET /api/events`

事件列表，新的在前。

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `status` | string | 空 | 按状态过滤 |
| `camera` | string | 空 | 按摄像头过滤 |
| `limit` | int | 100 | 1—1000 |
| `offset` | int | 0 | 分页 |

响应：

```json
{
  "count": 2,
  "items": [
    {
      "id": 96, "camera": "live", "track_id": 1096,
      "start_frame": 15340, "end_frame": 15354,
      "start_sec": 505.04, "end_sec": 505.5,
      "ratio": 1.0, "capture": "captures/live_1796458346254.jpg",
      "status": "open", "created_at": "2026-12-05 16:12:00"
    }
  ]
}
```

字段说明：

| 字段 | 含义 |
|---|---|
| `id` | 事件 id（数据库自增） |
| `camera` | 摄像头 / 片段名 |
| `track_id` | 跟踪轨迹号（同一个人同一段视频内稳定） |
| `start_sec` / `end_sec` | 事件在视频中的起止秒 |
| `ratio` | 判定窗口内"没戴"的比例（0—1） |
| `capture` | 抓拍图相对路径，取文件名拼 `/captures/<文件名>` |
| `status` | `open` / `handled` / `false_positive` |

### `GET /api/events/{id}`

单条事件；不存在返回 404。

### `POST /api/events/{id}/status`

```json
{ "status": "handled" }
```

响应：`{"ok": true, "id": 96, "status": "handled"}`

错误：`status` 非法 → 400；id 不存在 → 404。

## 二、统计

### `GET /api/stats`

| 参数 | 说明 |
|---|---|
| `day` | 可选，`YYYY-MM-DD`；不传=全部 |

响应：

```json
{"items": [{"day": "2026-12-05", "camera": "live", "total": 7,
            "false_positive": 0, "handled": 3}]}
```

## 三、实时

### `GET /api/live/status`

```json
{"running": true, "fps": 14.6, "events_emitted": 3}
```

`events_emitted` 是本次进程启动以来产生的事件数（不是总数）。

### `GET /api/stream`

- 返回 `multipart/x-mixed-replace; boundary=frame` 的 MJPEG 流；
- 页面用 `<img src="/api/stream">` 直接显示；
- 模型预热期间返回一张 "warming up" 占位图。

### `GET /api/health`

```json
{"ok": true, "db": "...", "events": 1, "live_video": "moira_8s_540p.mp4", "live_running": false}
```

## 四、ROI（工地范围）

只报**中心落在多边形内**的人，用来挡掉马路上的行人。坐标是归一化的 `[x, y]`（0—1），按顺序连成多边形。

### `GET /api/rois`

```json
{"cameras": {"live": {"enabled": true, "points": [[0.0, 0.55], [1.0, 0.55], [1.0, 1.0], [0.0, 1.0]]}}}
```

### `PUT /api/rois/{camera}`

```json
{"points": [[0.05, 0.6], [0.7, 0.6], [0.7, 1.0], [0.05, 1.0]], "enabled": true}
```

- 少于 3 个点 → 400；坐标不在 0—1 → 400；
- 保存后**立即生效**，实时推理会按新多边形过滤，不用重启。

### `DELETE /api/rois/{camera}`

删除该摄像头的 ROI（恢复"不过滤"）。

**限制**：ROI 只适合**固定机位**。镜头会平移/变焦时，多边形对不准，可能把真违规也切掉。

## 五、静态资源

| 路径 | 内容 |
|---|---|
| `GET /` | 事件中心 `index.html` |
| `GET /live.html` | 实时监控 |
| `GET /stats.html` | 统计 |
| `GET /theme.css` | 主题（白天/黑夜变量） |
| `GET /nav.js` | 统一顶栏 |
| `GET /captures/{name}` | 抓拍图；`name` 不允许含路径分隔符 |

## 六、配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `P2_DB` | `demo/p2_demo/app.db` | 数据库路径 |
| `P2_CAPTURES` | `demo/p2_demo/captures` | 抓拍目录 |
| `P2_LIVE_VIDEO` | 仓库样例 `demo/sample/moira_8s_540p.mp4` | 实时视频；不存在时自动回退到样例 |
| `P2_LIVE_START` | 505 | 从第几秒开始循环（用样例时为 0） |
| `P2_LIVE_LEN` | 45 | 循环片段长度（秒，0=整段） |
| `P2_ROIS` | `demo/p2_demo/rois.json` | ROI 配置文件 |

## 七、规划中的接口（未实现，前端可先做页面）

> 标 ⏳ 的是"后端未实现"，前端可先按此契约做 mock，实现后直接替换。

| 接口 | 说明 | 状态 |
|---|---|---|
| `GET /api/cameras` | 摄像头列表（id、名称、地址、状态） | ⏳ |
| `POST /api/cameras` | 新增摄像头 | ⏳ |
| `DELETE /api/cameras/{id}` | 删除摄像头 | ⏳ |
| `GET /api/settings` | 阈值、冷却时间、最小人体高度等 | ⏳ |
| `PUT /api/settings` | 修改设置 | ⏳ |
| `GET /api/events/export.csv` | 导出事件表 | ⏳ |
| `WS /api/live/events` | 事件推送（替代 2 秒轮询） | ⏳ |

**约定**：新增接口先在本节写契约，确认后再实现；实现完成后把状态改成 ✅ 并注明版本号。

## 八、Mock 说明

`python scripts\make_uikit.py --zip ...` 生成的 UI 开发包里，`mock_server.py` 实现了本文档**第一节到第三节**的全部接口（返回假数据）。

新增接口后，同步更新 `make_uikit.py` 里的 `MOCK` 字符串，组员重新打包即可拿到新 mock。


