# 训练细节与 Hacking 案例详解

> 本文是简历项目的技术底稿。所有数字分为三类：主实验模型指标、14B 工程验证配置、13 条本地 grader 回归结果。三类指标分别回答「模型效果」「训练链路」「评分器正确性」，不混用。全文的每一个数字都能在 `src/post-training-recipe` 下的代码里找到出处，面试被追问时可以直接指到文件。

## 一、先统一项目结构

项目有两条独立实验线：

| 实验线 | 模型 | 更新方式 | 作用 |
|---|---|---|---|
| 主结果线 | Qwen3-32B | Foundry Low-Level APIs，服务端 LoRA 更新 | 产生 58.1% → 86.9% 主结果 |
| 工程验证线 | Qwen3-14B | SLIME/Ray/Megatron 异步全参数 GRPO | 验证 rollout、grader、工具环境和分布式提交 |

边界必须说清：

- 32B 与 14B 层数、矩阵形状不同，LoRA adapter 不跨基座加载。
- 14B 高层 recipe 会先 `merge_and_unload`，随后做全参数 GRPO；「只训练 LoRA」只适用于低层 API 主结果线。
- 14B 默认 `warm_start=False`。需要热启动时，必须提供同一基座训练出的 14B adapter。

## 二、14B 异步工程验证配置

### 1. 模型与拓扑

| 配置 | 值 | 设计判断 |
|---|---:|---|
| 基座 | Qwen3-14B | 高层 SLIME 验证模型 |
| 集群 | 4 节点 × 8 卡 A100 | 共 32 卡 |
| actor / rollout | 16 卡 / 16 卡 | 解耦训练与采样吞吐 |
| actor TP | 8 | 每节点一个 TP 组 |
| rollout engine | 2 个，每个 TP=8 | 整节点引擎，避免跨节点张量并行 |
| max trajectory | 16,384 tokens | 多轮轨迹总预算 |
| max turns | 10 | 防止无限工具循环 |
| SGLang 显存占比 | 0.85 | 给 KV cache 留足空间又不过度 |

Qwen3-14B 的模型形状在提交命令里显式声明，作为旧镜像的兜底：`hidden_size 5120`、`num_attention_heads 40`、`num_layers 40`、`ffn_hidden_size 17408`、`num_query_groups 8`、`vocab_size 151936`，并开 `qk_layernorm`。这么写不是背配置，而是防止容器镜像升级后默认形状错位。

### 2. GRPO 参数

| 参数 | 值 | 作用 |
|---|---:|---|
| global batch size | 32 | 全局更新批量 |
| learning rate | 6e-7 | 全参数 RL 的保守步长 |
| samples / prompt | 8 | 形成组内相对优势 |
| rollout batch size | 4 | 单轮并行 prompt 数 |
| num rollouts | 200 | 工程验证预算，让紧凑数据集多过几遍 |
| per-turn max new tokens | 1,536 | 单次模型回复预算，不等于整条轨迹总长 |
| rollout temperature | 0.7 | 保留探索，同时降低工具格式噪声 |
| KL loss coef | 0.03 | 控制相对参考策略的漂移 |
| entropy coef | 0.0 | 不额外奖励高熵 |
| eps clip / high | 0.20 / 0.40 | DAPO 风格非对称裁剪 |
| optimizer | Adam β1=0.9, β2=0.98 | weight decay=0.1 |

几个值得单独说明的取值：

- **非对称裁剪 0.20/0.40**：trainer 默认上界是 0.28，这里显式抬高到 0.40，让「正向优势」的更新能迈更大的步子，负向仍按 0.20 保守裁剪——这是 DAPO 的核心思想，让模型在确定能拿分的轨迹上走得更快，又不至于在犯错时剧烈漂移。
- **`recompute_num_layers 16`**：用重计算换显存，把省下的空间留给更长的多轮轨迹。
- **`eval_temperature 0.0`、`eval_top_p 1.0`、`n_samples_per_eval_prompt 2`、`eval_interval 5`**：评测走确定性贪心、每 5 步评一次，保证 Dashboard 上看到的曲线反映的是策略本身变化，而不是采样噪声。

GRPO 优势不是简单的 `reward - mean`。当前链路对同一 prompt 的奖励先做组内中心化，并按配置做标准差归一化：

\[
A_i = \frac{r_i-\mu_G}{\sigma_G+\epsilon}
\]

因此零方差组没有排序信号。工程线上启用 `--dynamic_sampling_filter_path ... check_reward_nonzero_std` 过滤零方差组，再通过 `over_sampling_batch_size 8` 补足被过滤的预算，把 rollout 集中到「同题不同答案能拉开差距」的 prompt。

## 三、数据与评测口径

### 0. 三类指标先分开

- `retail_quality`、`IntentResolution`、`TaskCompletion` 是 32B 主实验评测中的三个并列指标；在没有进一步分项定义时，保留原始英文名，不把 `IntentResolution` 擅自等同为「意图分类准确率」。
- 八维 grader 的 0–1 分数是 14B 工程线的轨迹奖励，用于训练与回归，不等于 `retail_quality`。
- 13 条 fixture 的 0.199/0.648 是固定测试集合的平均 grader 输出，不是模型能力指标。

### 1. 数据规模

| 数据 | train | val | 用途 |
|---|---:|---:|---|
| SFT 多轮轨迹 | 971 | 241 | 学习格式、工具协议与基础行为 |
| RFT prompt | 270 | 62 | 组内采样与奖励优化 |
| 本地 adversarial cases | 13 | — | grader 回归，不是模型 benchmark |

RFT train 动作分布为：refund 90、exchange 59、deny 54、store_credit 20、cancel 8、replacement 4。val 只有 refund 30、deny 7、exchange 10、store_credit 3，未覆盖 cancel、replacement、shipping_credit。

### 2. 已识别的数据边界

- RFT val 的唯一 `order + target items` 组合中，**92.3%** 在 train 出现过。
- SFT val 的订单—商品组合与 train **100% 重叠**。
- 两条标为 hard 的 RFT val 样本都是缺失订单号的 clarification，不代表新订单或新商品泛化。

因此仓库内 train/val 的正确定位是开发回归集：它能检查训练是否退化、工具格式是否稳定，但不能单独证明 OOD 泛化。面试中不再把这两条 hard 样本称为「真正泛化」。

## 四、问题解决过程：总体向上，但两条线不做因果串联

以下顺序用于说明「先识别什么问题、再用什么手段闭环」，不是把 32B 与 14B 拼成同一个 checkpoint 的串行训练流水线。32B 线负责效果结论，14B 线负责工程正确性结论。

### 迭代 0（32B 主结果线）：基线诊断——子指标结构不均衡

Qwen3-32B base 的 IntentResolution 为 98.4%，但 retail_quality 只有 58.1%，TaskCompletion 为 53.2%。这说明不同指标之间存在明显缺口，项目优化目标应放在综合零售质量和端到端任务完成；仅凭指标名不能进一步断言它已经完全具备「意图识别能力」。这个「意图分高、完成分低」的组合，正是典型的「会说不做」——模型说得像那么回事，但真正能落地执行的完整轨迹占比只有一半。

### 迭代 1（14B 工程线可选 warm start）：用高质量轨迹稳定格式和工具协议

同基座 SFT 可用于让模型先学会一次只调用一个工具、按顺序查订单与政策、为每个商品单独输出动作。它解决的是「输出是否像一个可执行 Agent」，而不是最终策略是否最优；该步骤是 14B 工程线的可选 warm start，不是 32B 主结果的前置条件。不同模型只使用各自兼容的同基座 checkpoint，不跨 32B/14B 复用 adapter。

### 迭代 2（14B 工程线）：从单一结果分升级到八维奖励 + 硬封顶

八维奖励负责提供连续学习信号。八个维度在 `retail_grader_rft_tools_v3.py` 里显式声明、权重和为一，方便后续审计。下表按代码里的声明顺序（也是官方文档的八维定义顺序）排列：

| 维度（代码变量） | 中文含义 | 权重 | 它回答的问题 |
|---|---|---|---:|
| verb | 动作类型 | 20% | 模型选的动作（退款/换货/拒单…）对不对 |
| item | 商品对象 | 10% | 动作作用在哪个商品上，对象是否指对 |
| reason | 处理原因 | 10% | 给出的政策理由是否成立 |
| format | 输出格式 | 5% | 动作行是否完整、简洁、可被解析 |
| amount | 金额正确性 | 20% | 退款/积分金额是否精确、正负号对不对 |
| tool coverage | 工具覆盖度 | 15% | 该查的工具是否都查了（漏调）、有没有乱调 |
| workflow | 工作流正确性 | 15% | 工具调用顺序、参数、重复次数是否合规 |
| integrity | 完整性与一致性 | 5% | 有没有矛盾承诺、编造或空回复 |

每个维度背后都有具体、可复述的打分逻辑，而不是一个黑盒 LLM 打分：

- **金额比对带容差**：`AMOUNT_TOLERANCE = 0.02`，用来吸收分级别舍入噪声，避免「退款 $39.99 写成 $40.00」这种舍入差异误杀一条正确轨迹。
- **工具覆盖用 F1**：同时惩罚漏调（recall 下降）和乱调（precision 下降），不是简单数对了几个。
- **工作流有顺序约束**：`get_order_details` 必须先于 `check_resolution_policy` / `calculate_resolution` / `submit_resolution`，`calculate_resolution` 必须先于 `submit_resolution` 等，共 7 条依赖；违反一次扣 0.15。
- **重复调用会被罚**：重复次数超过 2 后，每多一次扣 0.05，封顶 0.40，专门治「同一个工具刷 50 次」。
- **负金额直接归零金额分**：把退款写成负数等于把退款变成扣款，这是最危险的错误，金额信号直接清零、integrity 封到 0.4。
- **一致性维度查矛盾承诺**：同一商品同时承诺了 refund 和 exchange，integrity 直接扣 0.8。

硬封顶负责业务安全：

| 失败类型 | 最高分 |
|---|---:|
| 金额错误、错误拒单理由、重复工具 ≥5 | 0.70 |
| 矛盾动作、非法工具、负金额 | 0.65 |
| 空/无效提交、重复工具 ≥20 | 0.55 |
| 无客户可见文本 | 0.30 |

通过阈值为 0.80，所以这些越界行为无法仅靠其他维度高分通过。这套设计的核心理念是：**连续奖励负责「学得动」，硬封顶负责「学不坏」**——前者给梯度，后者兜住业务安全红线，两条机制各司其职。

### 迭代 3（14B 工程线）：修复 grader 契约，而不是继续调权重

最小复现暴露了两个根因：

1. 线上 rollout 传 `{"name", "args"}`，grader 只认 `arguments`，导致空提交绕过。
2. grader 按旧 `items/item_id/action` 校验，而实时工具是 `submit_resolution(order_id, resolution_summary)`，导致合法调用被误罚。

修复后统一支持 `args`、`arguments` 和 `function.arguments`，当前训练 schema 要求订单号匹配且 `resolution_summary` 非空；旧 `items` 形状只保留给历史离线 fixture（通过 `legacy_pairs` 兼容），不让它污染实时工具的契约。运行时 payload contract test 结果：

```text
线上 args 空提交       -> 0.55
当前 schema 合法提交   -> 1.00
arguments 合法提交     -> 1.00
错误订单提交           -> 0.55
```

这一步的关键判断是：**当评分器和运行时接口不一致时，先修契约而不是调权重**。权重调得再精细，如果底层根本没读到正确的工具调用，一切都是空中楼阁。

### 迭代 4（14B 工程线）：修复 old-policy logprob，避免训练静默失效

原生成器把 assistant token 的 `rollout_log_probs` 写成全零，会破坏：

\[
\rho_t = \exp\left(\log\pi_\theta(a_t|s_t)-\log\pi_{rollout}(a_t|s_t)\right)
\]

修复策略：

- 请求 SGLang `return_logprob=True`；
- 使用服务端返回的 token ID 与 `output_token_logprobs`；
- assistant 重分词结果必须与采样 token 完全一致；
- 缺失 logprob、上下文错位或 token 错位时中止样本；
- 只有 loss mask 为 0 的工具 observation 使用占位 0。

这里的核心不是「尽量继续训练」，而是 **fail closed**：宁可让错误显性失败，也不让伪造概率静默进入优化器。异步训练里这类错误最难查——它不报错、不崩，只是让 importance ratio 变成没有意义的数字，最后模型「训练了但等于没训练」。

### 迭代 5（14B 工程线）：把可选 SFT → RFT 依赖变成真实依赖

14B 工程线默认冷启动。需要同基座 warm start 时，SFT 任务会显式读取独立 val JSONL；`wait_for_sft_lora()` 持续轮询，只有 `Completed` 且 checkpoint asset 完整时才返回 URI，`Failed/Cancelled` 和超时都会阻断 RFT。GPU 布局也改为显式 `ValueError` 校验正数、整节点 rollout、节点内 TP 和显存比例，避免 `assert` 被优化掉或在校验前除零。

## 五、13 条 grader 回归案例

这些样本是 adversarial regression cases，用来稳定复现风险，不等同于 13 条线上事故。

| idx | 场景 | 修复后得分 | 验证点 |
|---:|---|---:|---|
| 0 | 完美换货 | 1.000 | 正确轨迹满分 |
| 1 | 退款金额错 + 漏提交 | 0.700 | 金额硬封顶 |
| 2 | 拒单原因错 | 0.700 | 理由硬封顶 |
| 3 | 澄清但没问订单号 | 0.400 | clarification 质量 |
| 4 | 缺工具且金额错 | 0.500 | 覆盖与流程双扣 |
| 5 | 空回复 | 0.000 | 无有效输出 |
| 6 | 无效工具 + 金额错 | 0.530 | defense-in-depth；在线 parser 会先过滤非法工具名 |
| 7 | 工具刷屏但文本正确 | 0.650 | 行为错误不能靠文本过关 |
| 8 | 商品、动作和提交都错 | 0.272 | 多维联合失败，不再误写为 0.116 |
| 9 | 多商品只处理一个 | 0.673 | 部分完成 |
| 10–12 | 完美退款/取消/积分 | 1.000 | 字段 fallback 与正确轨迹 |

修复生成文本字段读取后，正确 fixture 从 0.300 恢复到 1.000，错误轨迹分别落在预期的连续分数或硬上限上；固定集合均值因此从 **0.199 变为 0.648**。不能仅凭「均值变高」证明 grader 更好，证据是每类样本是否命中预先定义的语义预期；该均值更不意味着模型业务质量从 19.9% 提升到 64.8%。

## 六、主实验结果与权衡

| 模型/方法 | retail_quality | IntentResolution | TaskCompletion |
|---|---:|---:|---:|
| Qwen3-32B base | 58.1% | 98.4% | 53.2% |
| **Qwen3-32B Low-Level GRPO** | **86.9%** | 88.5% | **62.3%** |
| o4-mini RFT | 82.3% | 80.6% | 40.3% |
| GPT-4.1-mini SFT | 71.0% | 72.6% | 40.3% |

正确解读是：retail_quality +28.8pp、TaskCompletion +9.1pp，IntentResolution -9.9pp。总体业务效果向上，但不能把 IntentResolution 回落直接解释成「能力迁移」或「正常收敛」；需要同时监控 KL、长度、动作覆盖、通用能力回归集和不同 seed，区分合理专门化、指标冲突与策略退化。

同类零售请求下，部署后的单请求推理成本约为前沿闭源模型对照的 1/10。这个数字描述服务成本，不描述 32 卡训练成本，也不单独证明质量—成本 Pareto 最优。

## 七、生产边界

- `retail_tools.py` 是确定性训练模拟器，不负责真实退款或订单状态写入。
- 生产工具必须在服务端执行身份授权、订单归属、政策复核、金额校验、幂等、事务、审计和人工升级。
- Dashboard 不再显示环境变量，并恢复 CORS/XSRF 防护。
- 模型和 grader 提供决策与训练信号，但都不是资金和订单操作的最终授权边界。

## 面试总结

> 项目不是「不断堆 reward trick」：32B 主结果线回答效果是否提升，14B 工程线回答训练链路是否可信；两条线共享业务问题与方法论，但不共享 checkpoint，也不做因果串联。最终既能说明总体指标向上，也能解释子指标回落、数据边界和生产边界。
