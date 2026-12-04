# 配乐静音询价 API

制片与配乐授权方谈判时，需要回答一个问题：**多静音一段，能少买多少授权时长？**

本服务用 FastAPI + SQLite 建模同一首曲子在成片中的配乐使用情况，并按“静音段数”
逐档给出最短授权时长与对应的一组静音段号。

## 业务规则

1. 一首曲子在成片里被切成 **至多 18 段**，每段有段号和起止毫秒（半开区间
   `[start_ms, end_ms)`）。
2. 每段只能 **整段静音**，不允许静音一部分。
3. 多段配乐在时间上重叠时，授权时长 **重叠只计一次**（按并集计算）。
4. 导演可以标注若干 **必听时段**；必听时段必须 **连续有声**，即时段内每个时刻
   都至少被一段保留（未静音）的配乐覆盖。
5. 询价表从 **全留（静音 0 段）到全关（静音 n 段）**，逐档列出：
   - 该档可达的 **最短授权时长（毫秒）**；
   - 达到该时长的 **一组静音段号**（同长方案按段号字典序确定地取一组）；
   - 相对全留基线 **少买的毫秒数**；
   - 不可行的档同样列出，`feasible=false`。
6. 计算期间导演仍可追加必听时段。接口在每次计算后重新读取标注，直到连续两次
   快照一致才返回，因此整份询价表反映的是 **返回时已登记** 的必听标注
   （响应字段 `snapshot_stable` 标识返回前标注是否已稳定）。

## 算法

段数 n ≤ 18，可直接枚举全部 2^n（≤ 262 144）个子集：

- **坐标压缩**：把所有段和必听时段的端点排序，切成若干基础时间片；每段、每个
  必听时段都表示为时间片上的位掩码。
- **子集 DP**：对每个段子集增量维护“时间片并集掩码”和“并集毫秒数”，保证重叠
  只计一次，O(2^n · n) 个整数位运算。
- **可行性**：必听时段覆盖的所有时间片，必须都被某个保留段覆盖
  （`required_mask & ~kept_union == 0`），否则必听时段内会出现无声缺口。
- 对每个静音段数 k 取最短时长方案；18 段满配实测约 0.3–0.4 秒。

## 启动方式（Docker Compose）

```bash
docker compose up --build
```

打开交互式文档： <http://localhost:8000/docs> （Swagger UI，可直接 Try it out）。

SQLite 数据文件位于命名卷 `music_data` 内的 `/data/music.db`，容器重启数据保留。

### 不用 Docker 的本地运行方式

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MUSIC_DB_PATH=./data/music.db .venv/bin/python -m uvicorn app.main:app --reload
```

## /docs 演示流程

1. `POST /demo/reset` 清空数据。
2. `PUT /segments` 整批录入配乐段，例如：

   ```json
   {"segments": [
     {"seg_index": 1, "start_ms": 0,    "end_ms": 1000},
     {"seg_index": 2, "start_ms": 800,  "end_ms": 2000},
     {"seg_index": 3, "start_ms": 3000, "end_ms": 4000}
   ]}
   ```

3. `POST /must-listen` 导演标注必听时段，例如 `{"start_ms": 900, "end_ms": 950}`；
   该接口在询价计算期间也可以随时调用。
4. `GET /quotation` 获取完整询价表。上例返回（有节选）：

   | 静音段数 | 可行 | 最短授权时长 | 静音段号 | 说明 |
   |---|---|---|---|---|
   | 0 | 是 | 3000 ms | `[]` | 全留基线，并集 = [0,2000)+[3000,4000) |
   | 1 | 是 | 2000 ms | `[2]` | 段1 单独即可覆盖必听区 |
   | 2 | 是 | 1000 ms | `[2,3]` | 只留段1 |
   | 3 | 否 | null | `[]` | 必听区无人覆盖 |

5. 再 `POST /must-listen` 追加 `{"start_ms": 3500, "end_ms": 3600}` 后重新询价，
   段3 也被必听约束锁定，可行档相应减少。

## HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/segments` | 查看全部配乐段 |
| PUT | `/segments` | 整批替换配乐段（≤18，段号唯一） |
| POST | `/segments` | 新增/按段号覆盖单段 |
| DELETE | `/segments/{seg_index}` | 删除一段 |
| GET | `/must-listen` | 查看必听时段 |
| POST | `/must-listen` | 追加必听时段（询价进行中也允许） |
| DELETE | `/must-listen/{id}` | 删除必听时段 |
| GET | `/quotation` | 完整询价表（全留→全关逐档） |
| POST | `/demo/reset` | 清空全部数据 |
| GET | `/health` | 健康检查 |

主要校验：段号 1–18 且全表至多 18 段；`end_ms > start_ms`、毫秒非负；违规返回
422，删除不存在的资源返回 404。

## 并发语义

- SQLite 以 WAL 模式打开，写（追加必听时段）与读（询价快照）互不阻塞。
- `GET /quotation` 内部循环：计算 → 重新读取必听标注 → 与本次快照比对，一致才
  返回；默认最多 5 轮。若标注持续变化到上限，返回最后一轮结果且
  `snapshot_stable=false`。

## 测试

```bash
.venv/bin/python -m pip install pytest httpx
.venv/bin/python -m pytest
```

覆盖内容：

- `tests/test_solver.py`：并集去重、必听约束、不可行档、空数据、同长方案
  字典序、多个必听时段等纯算法用例；
- `tests/test_api.py`：全部 HTTP 接口、18 段上限与参数校验、端到端询价；
- `tests/test_quotation_service.py`：计算期间追加必听时段的重算逻辑，含真实
  SQLite WAL 连接的并发读写集成测试。

## 目录结构

```
app/
  config.py             # 配置（DB 路径、18 段上限）
  database.py           # SQLite 连接、WAL、建表
  models.py             # Pydantic 请求/响应模型
  solver.py             # 纯算法：坐标压缩 + 子集枚举
  quotation_service.py  # 稳定重读循环（计算期间可追加标注）
  main.py               # FastAPI 路由
tests/                  # pytest 测试
Dockerfile, docker-compose.yml, requirements.txt
```
