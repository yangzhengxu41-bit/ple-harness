# my-harness

PLE（Physical-Engineering's Last Exam）参赛 harness：planner → worker → verifier 三段式，协议 v1 自写实现。

- `serve.py`：WebSocket 服务 + agent 循环（工具 bash/read_file/write_file/mcp_call、时间预算、重试、usage 上报）。
- `submission.yaml`：声明模型与启动方式（默认 google-cloud/claude-opus-5-5，实测后可换）。
- `artifacts/`：须由官方 kit 的 eval/run.py 在 dev 集上生成后填入（当前为空占位，不可直接提交）。

本地自测（不依赖官方 kit）：`../tests/smoke_local.py` 用假模型+假评测器验证协议闭环。
正式校验须在有 Docker 的机器上跑官方 kit check / eval/run.py。
