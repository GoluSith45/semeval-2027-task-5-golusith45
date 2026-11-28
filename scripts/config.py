# -*- coding: utf-8 -*-
"""
配置文件。你只需要准备 API Key，见下面第一条注释。
"""
import os

# ============ API Key ============
# 仓库里不含私钥。两种给法，任选其一：
#   1) 设环境变量 DEEPSEEK_API_KEY
#   2) 在 scripts/ 下放一个 config_local.py，写 API_KEY = "sk-..."
#      这个文件已在 .gitignore 里，不会被提交
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
try:
    from config_local import API_KEY as _LOCAL_KEY  # noqa: F401
    if _LOCAL_KEY:
        API_KEY = _LOCAL_KEY
except Exception:
    pass
# ===================================

# DeepSeek 官方接口地址（不要改）
BASE_URL = "https://api.deepseek.com/chat/completions"

# 模型名。2026-11 实测：服务端只有 deepseek-flash 与 deepseek-v4-pro 两个。
# 旧名 deepseek-chat 仍被静默重定向到 deepseek-flash（HTTP 200，但返回的 model 字段是 deepseek-flash）。
# 这里显式写成新名字，避免以后重定向被取消。
# deepseek-flash 便宜、快，做批量打分足够；deepseek-v4-pro 更强但更贵，只在最后冲刺时对比一次。
MODEL = "deepseek-flash"

# temperature：0 表示尽量确定性输出。做评测时强烈建议 0
TEMPERATURE = 0.0

# 单次回复最大 token 数。这个值必须给足，原因见下面 EFFORT 的说明。
# 实测（2026-11-24）：
#   设 600  -> 推理 758 token 把额度吃光，content 为空，5 条挂 3 条。
#   设 2000 -> 简单 prompt（v2，要求先写分析）10 条全成功。
#   设 2000 -> 带六档锚点的 v4 prompt，20 条挂 6 条（推理变长了），且解析失败的两条
#             日志里能看到 JSON 被截成 '{"modifier'，属于额度耗尽的连带现象。
#   设 4000 -> v4 跑 20 条 0 失败，但跑 150 条失败 25 条（16.7%）。原因是个别句子长、
#             推理跟着变长，固定额度对不同难度的样本余量不同。
# 所以正式全量跑批用 6000。推理长度随 prompt 复杂度与句子长度上升，这个值不要再往下调。
# 设 16384（2026-11-25 实测）：同一行数据在 6000 下 completion_tokens=5499，
# 已经贴着上限，稍长一点就 finish_reason=length；改成 16384 后同一行只用 2634 token
# 就正常结束，单次耗时 16s，而走「6000 失败 -> 12000 -> 16384」三档重试要 2-3 分钟。
# 结论：额度给小了不但丢行，还慢三倍。
MAX_TOKENS = 16384

# 推理强度。None = 用服务端默认（high）。可选 "low" / "high" / "max"。
# 设成 "low" 能显著降低推理 token（省钱、提速），但可能降低语义判断质量。
# 是一个值得做对照实验的旋钮，不要在没测过的情况下直接用 low 跑正式结果。
EFFORT = None

# 每次请求失败后的重试次数
MAX_RETRY = 3

# 每次请求之间的间隔（秒），避免触发限流。太慢就调小，报 429 就调大
SLEEP_BETWEEN = 0.5

# 项目根目录（一般不用改）
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
PROMPT_DIR = os.path.join(ROOT, "prompts")
RESULT_DIR = os.path.join(ROOT, "results")
LOG_DIR = os.path.join(ROOT, "logs")
