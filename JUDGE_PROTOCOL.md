# QA 离线质量

LLaMA Questions、TriviaQA、WebQuestions 的逐题模式使用固定的 Kimi-Audio-Evalkit 语义裁判模板，来源提交为 `a65bd4243dd280daa685e35a5cfd69c371315c06`。模板以 MIT 许可复用，见 [许可](JUDGE_UPSTREAM_LICENSE.txt) 和 [上游实现](https://github.com/MoonshotAI/Kimi-Audio-Evalkit/blob/a65bd4243dd280daa685e35a5cfd69c371315c06/almeval/datasets/ds_refqa.py)。

LLaMA 返回唯一 Correct/Incorrect，TriviaQA/WebQuestions 返回 JSON judgment。按含义等价或包含正确答案判分。按[评分模板](examples/scoring.json)填写裁判的 `base_url`、`model` 和 `revision`，按端点能力选择是否传入 `thinking`。客户端从 `api_key_env` 指定的环境变量读取认证凭据，省略该字段时读取 `OPENAI_API_KEY`。原始回执按运行归档，分享前需检查回执内容。

评分输入是已冻结的问题、参考答案和模型输出。T2T/S2T 直接使用输出文本；T2S/S2S 使用输出 WAV 的 ASR 转录并独立评 UTMOS。评分覆盖每个数据集×模态×并发的首轮全部计划样本。质量评分不重发生成请求。

Acc = 判为正确的数量/计划样本数，同时提供正确数量/有效评分数量。生成失败、评分失败、未执行和评分器缺失单独计数。HTTP 错误、超时、裁判格式无效均不回退到字符串匹配。成功结果缓存绑定问题、答案、候选回复、裁判模型/版本、模板 hash 和配置；失败重试保留历史记录。

系统提示词只用于生成；裁判模板只用于离线评分。客户端不把参考答案或裁判指令交给被测模型。本协议不声称复现论文中未固定的评分器快照；模板也不包含额外的提示注入防护。真实服务评测和客户端的本地模拟测试应分别记录。

## LLaMA.QA 分组判分

`e2e score --score-config` 支持配置 `judge.batch_size`。省略或设为 `1` 使用逐题模板。设为 `50` 时，每个模态、并发和轮次内按冻结题序每组最多 50 道，以一次请求逐题判断。300 题全部生成、转写成功时，每格用 6 个判分请求。TriviaQA 和 WebQuestions 继续使用逐题模板。

分组请求跨评测格共用线程池和限流窗口，按进入窗口的顺序发放并发许可。`judge.batch_concurrency` 设置窗口上限，默认 32 路，初始值为 16 路与上限的较小值。收到 HTTP 429 后按 `Retry-After` 暂停并把并发降为原来的约三分之二，连续成功后逐步增加。ASR 转写与 UTMOS 照常执行，线程池只并发外部判分。

`judge.batch_max_tokens` 用于分组请求，省略时采用服务端默认输出限制。`judge.max_tokens` 用于逐题请求，默认 1,024。裁判返回一个纯 JSON 对象，键为请求内编号，值为 `correct` 或 `incorrect`。解析要求自然停止并覆盖全部编号，允许返回顺序变化。重复、额外、缺失编号以及截断都会使整组判分失败，其他组合及 ASR、UTMOS 结果仍独立记录。重新运行评分时重试该组，保留此前的原始回执及题目分母。

分组模式使用独立模板和缓存，记录模型、配置、题序、实际输入、原始响应及每题在组内的位置。正式对照时，父和候选使用相同判分模式与组大小。先用同一批实际转写对照两种模式的逐题一致性，再据此选择后续整轮的判分口径。
