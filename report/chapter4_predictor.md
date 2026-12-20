# 第四章 面向 LLM 调度的改进 ListMLE 与策略梯度排序模型设计与实现

在大语言模型（LLM）在线推理服务中，自回归解码长度在生成结束前不可预知，传统的先来先服务（FCFS）调度容易因长输出请求占用计算与显存槽位而引发严重的队头阻塞（Head-of-Line Blocking）。Fu 等人（NeurIPS 2024）在 *Efficient LLM Scheduling by Learning to Rank*（vLLM-LTR）中提出将输出长度预测建模为列表级排序学习（Learning-to-Rank, LTR）问题，利用 ListMLE（Xia et al., ICML 2008）预测请求间的相对长短顺序以逼近最短作业优先（SJF）调度，并要求预测器高度轻量，以免增加在线排队开销。

本章在严格遵循组内数据接口（`docs/interface.md`：仅读取提示词侧特征、输出有限实数且“越小越先执行”）以及**单模型超低时延部署约束（不采用多模型集成）**的前提下，围绕原论文标准 ListMLE 的理论缺口，设计了统一的轻量排序框架 **HTS-LTR**：在单个 `[128, 64]` 双头网络上，融合面向平局与等待时间代价的不确定性调制排序目标，并进一步结合 Plackett-Luce 策略梯度（REINFORCE）直接对齐不可微的真实排队延迟。在 50,000 条 Stanford Alpaca 正式数据集上的严格单模型实验表明，本文方法将测试集 Kendall's $\tau_b$ 从原论文基线 **0.5806 提升至 0.6123（+0.0317）**，Spearman's $\rho$ 提升至 **0.8068**，批内 SJF 理论差距缩减率从 **75.60% 提升至 78.64%**，端到端 CPU 推理仅需 **0.0160 ms/请求**，并已通过全部接口与请求 ID 核对交付给第五章调度仿真模块。

---

## 4.1 排序问题形式化与原论文（vLLM-LTR）的理论缺口

设并发训练批次包含 $N$ 条请求 $\mathcal{B} = \{r_1, \dots, r_N\}$，每条请求具有唯一整数标识 `request_id`、提示词特征向量 $\mathbf{x}_i \in \mathbb{R}^d$、真实输出长度 $L_i \in \mathbb{Z}^+$ 及以 10 token 为桶宽的分桶标签 $b_i = \lfloor L_i / 10 \rfloor$。排序模型 $f_\theta: \mathbb{R}^d \to \mathbb{R}$ 输出标量优先级分数 $s_i = f_\theta(\mathbf{x}_i)$，**$s_i$ 越小表示预期输出越短、越应优先调度**。令 $\pi = (\pi(1), \dots, \pi(N))$ 为按真实桶号升序排列的置换（$b_{\pi(1)} \le \dots \le b_{\pi(N)}$），效用 $u_{\pi(i)} = -s_{\pi(i)} / \tau$。Fu 等人（NeurIPS 2024）采用的标准 ListMLE 损失为：

$$\mathcal{L}_{\text{ListMLE}}(\mathbf{s}, \mathbf{b}) = \frac{1}{N} \sum_{i=1}^{N} \left[ \log \left( \sum_{j=i}^{N} \exp\left(u_{\pi(j)}\right) \right) - u_{\pi(i)} \right]$$

原论文（Fu et al., 2024, §4.2）已证明，相比直接做 10-token 分桶分类或精确长度回归，ListMLE 对不均衡的长度桶分布更稳健且不易过拟合；但与此同时，原论文也明确指出标准 ListMLE “对列表各位置赋予相同权重”且无法直接优化不可微的排序目标。结合第三章数据分布统计（`results/tables/length_stats.csv`：输出长度呈明显右偏分布，中位数 40 tokens、P90 达 120 tokens、最大值 964 tokens）来看，标准 ListMLE 在 LLM 调度场景下仍存在三处可进一步提升的核心不足：

1. **分桶并列噪声与队首位置不敏感**：按每 10 个 token 离散分桶（`bucket_size = 10`）后，大量短回答集中在少数低号桶内，单个训练批次（`batch_size = 32`）中必然出现较多同桶并列样本（ties）。标准 ListMLE 假设严格全序，会对同桶样本施加随机虚假梯度；且对队首短请求与队尾长请求赋予相同权重（Lan et al., UAI 2014），无法突出抑制队头阻塞的重要性。
2. **缺乏等待时间代价区分与长度波动建模**：在非抢占 SJF 调度理论（Smith, 1956）中，错排真实长度为 $L_i < L_j$ 的两请求导致的额外总等待时间精确等于 $L_j - L_i$，而标准 ListMLE 对大跨度错排缺乏显式惩罚；同时，正如原论文（Fu et al., 2024）所指出的，LLM 自回归采样使不同提问的输出长度波动差异极大（即“异方差”），同方差损失易过拟合模糊提问的随机采样翻转。
3. **代理损失与真实排队延迟的目标鸿沟**：真实批内平均完成时间 $\text{MCT}(\mathbf{r}) = \frac{1}{N}\sum_{k=1}^N \sum_{j=1}^k L_{r(j)}$ 是关于离散排队顺序 $\mathbf{r}$ 的不可微阶跃函数，纯监督代理损失无法直接对其求导优化。

---

## 4.2 统一模型设计：HTS-LTR 轻量分布排序与策略梯度对齐

为在**单个超轻量网络**内系统解决上述问题，本文构建了端到端一致的 **HTS-LTR** 排序框架，涵盖轻量分布骨干、调度代价感知排序目标与真实延迟策略梯度对齐三个有机衔接的组成部分。

### 4.2.1 轻量异方差分布排序网络与客观特征输入

原论文（Fu et al., 2024, §4.2）在 GPU 上采用 `OPT-125M` 末尾接线性层作为排序预测器；而在本课程项目的无 GPU 轻量复现约束下，我们以组长提取的 2,000 维提示词特征为输入，采用轻量双隐层结构 `[128, 64]`（引入 `LayerNorm` 与 `SiLU` 激活，总参数量仅 265K）替代重型预训练骨干，并将输出头设计为异方差双参数头 `DistributionalRankMLP`（`src/predictor/model.py`）：单次前向传播同时预测每条请求对数输出长度分布 $Y_i = \log(1 + L_i) \sim \mathcal{N}(\mu_i, \sigma_i^2)$ 的预期位置 $\mu_i$ 与固有波动幅度 $\sigma_i$（偶然不确定性）。推理时输出风险敏感优先级分数 $s_i = \mu_i + \alpha \sigma_i$（取 $\alpha = 0.25$），使高波动潜在长请求适当后移。

在输入侧，除组长交付的 2,000 维字符级 TF-IDF 稀疏矩阵外，考虑到行级 $L_2$ 归一化会丢失输入绝对长度与 Alpaca 换行上下文结构，我们在扩展组仅补充 4 维**无人工词典偏置的客观输入结构统计**（$\log(1+\text{input\_length})$、$\log(1+\text{char\_length})$、是否含换行分隔符及 $\log(1+\text{newline\_count})$），且严格仅在训练集拟合标准化参数，杜绝任何标签泄漏。

### 4.2.2 面向调度代价与不确定性调温的混合排序目标

针对分桶平局、SJF 错排代价与长度波动三大痛点，我们在 `src/predictor/loss.py` 中构造了统一的监督排序目标：

1. **保对称桶加权 Breslow-ListMLE**：结合生存分析中 **Breslow（1974）** 处理并列事件的块级风险集 $\mathcal{R}(i) = \{j \mid b_{\pi(j)} \ge b_{\pi(i)}\}$ 与仅依赖真实桶号的顶部衰减权重 $w(b_{\pi(i)}) \propto 1/\log_2(b_{\pi(i)} + 2)$（修正了 Lan et al., UAI 2014 按位置下标加权在平局时破坏对称性的缺陷）：
   $$\mathcal{L}_{\text{Sym-Breslow}} = \frac{1}{N}\sum_{i=1}^{N} w(b_{\pi(i)}) \left[ \log\left(\sum_{j \in \mathcal{R}(i)} \exp\left(u_{\pi(j)}\right)\right) - u_{\pi(i)} \right]$$
   保证同桶样本共享完全相同的风险集与权重，消除同桶内卷并强化队首短请求识别。
2. **异方差瑟斯顿-史密斯成对损失（HTS-Pair）**：依据 **Thurstone（1927）** 随机比较理论，在独立生成假设下 $Y_j - Y_i \sim \mathcal{N}(\mu_j - \mu_i,\; \sigma_i^2 + \sigma_j^2)$，请求 $i$ 短于请求 $j$ 的概率正比于均值差除以联合标准差。将其与非抢占 SJF 调度的 **Smith 交换代价** $\Delta_{ij} = \log(1 + L_j - L_i)$（批内归一化为 $\bar{\Delta}_{ij}$；借鉴 Wang et al., CIKM 2018 的代价加权成对框架）直接耦合：
   $$\mathcal{L}_{\text{HTS-Pair}} = \frac{1}{|\mathcal{P}|} \sum_{(i, j): b_i < b_j} \bar{\Delta}_{ij} \cdot \log\!\left(1 + \exp\!\left(\frac{\mu_i - \mu_j}{\tau_p \sqrt{\tfrac{1}{2}(\sigma_i^2 + \sigma_j^2) + \epsilon}}\right)\right)$$
   分母中的联合标准差起到了**“按不确定性自动调温”**的作用：对长度飘忽不定的模糊提问对自动轻罚以防过拟合，对确定性提问对自动锐化排序边界。同时配合异方差高斯负对数似然 $\mathcal{L}_{\text{NLL}}$（Kendall & Gal, NeurIPS 2017）校准 $(\mu_i, \sigma_i)$，得到总排序损失 $\mathcal{L}_{\text{HTS-LTR}} = \mathcal{L}_{\text{Sym-Breslow}} + 0.6\,\mathcal{L}_{\text{HTS-Pair}} + 0.3\,\mathcal{L}_{\text{NLL}}$；训练期结合指数移动平均权重平滑（EMA, `decay = 0.995`）稳定稀疏特征梯度，推理仍为单一模型、零额外耗时。

### 4.2.3 面向真实排队延迟的策略梯度对齐（Plackett-Luce REINFORCE）

为进一步打通“代理排序损失”到“真实不可微排队延迟”的最后一公里，借鉴排序学习领域成熟的强化学习范式——**Singh & Joachims（NeurIPS 2019, PG-Rank）** 与 **Oosterhuis（SIGIR 2021, PL-Rank）**，我们将同一单模型自然视为 Plackett-Luce 随机调度策略 $\pi_\theta(\mathbf{r} \mid \mathcal{B})$（效用 $u_i = -s_\theta(\mathbf{x}_i)/\tau_\pi,\; \tau_\pi=0.5$），开展 8 轮轻量策略梯度对齐微调（`src/predictor/rl_finetune.py`）：

- 对每个训练批次 $\mathcal{B}$（$N=32$），利用 Gumbel-Top-$k$ 技巧从 $\pi_\theta(\cdot\mid\mathcal{B})$ 精确采样 $K=8$ 条候选调度队列 $\mathbf{r}^{(1)}, \dots, \mathbf{r}^{(K)}$；
- 直接以每条采样队列弥合 FCFS 与 Oracle SJF 平均完成时间差距的比例作为环境奖励 $R(\mathbf{r}^{(k)}) = \frac{\text{MCT}_{\text{FCFS}} - \text{MCT}(\mathbf{r}^{(k)})}{\text{MCT}_{\text{FCFS}} - \text{MCT}_{\text{Oracle}}}$；
- 采用批内标准化组相对优势 $A^{(k)} = \frac{R(\mathbf{r}^{(k)}) - \bar{R}}{\text{std}(R)+\epsilon}$ 降低策略梯度方差（无需额外 Critic 网络），并加入参考策略分数锚定正则（$\beta = 0.5$）防止策略坍塌：
  $$\mathcal{L}_{\text{RL}}(\theta) = -\frac{1}{KN}\sum_{k=1}^{K} A^{(k)} \log \pi_\theta(\mathbf{r}^{(k)} \mid \mathcal{B}) + \beta \cdot \frac{1}{N}\sum_{i=1}^{N}\left(s_\theta(\mathbf{x}_i) - s_{\theta_{\text{ref}}}(\mathbf{x}_i)\right)^2$$

该策略梯度对齐不仅紧扣深度强化学习核心方法，且微调后依然输出**同一个 `[128, 64]` 单模型**，不增加任何在线推理开销。

---

## 4.3 严格控制变量的单模型消融与验证分析

### 4.3.1 核心里程碑单模型消融对比

所有实验均在本地 CPU（PyTorch 2.3.0）下严格使用 40,000 / 5,000 / 5,000 正式划分，以验证集指标选取最优单模型并在 5,000 条独立测试集上统一汇报。除经典排序相关性外，同步计算批内单机非抢占 SJF 理论延迟代理指标（300 次随机抽取 32 条并发请求，FCFS 基准 920.36 步，Oracle SJF 下界 496.83 步）作为第五章动态调度仿真的离线体检桥梁。表 4-1 汇总了 4 个核心里程碑的严格单模型对比结果（原始数据存于 `results/tables/predictor_ablation.csv` 与 `rl_finetune_comparison.csv`）。

**表 4-1 严格控制变量的单模型核心消融对比（5,000 条独立测试集，全部为单个 `[128, 64]` 模型，无集成）**

| 实验配置（全部为单模型） | 输入特征 | 测试集 $\tau_b$ | Spearman's $\rho$ | 成对准确率 | Top-20% 短请求召回 | 批内平均完成时间 (步) | 较 FCFS 降幅 | SJF 理论差距缩减率 | 参数量 / 稳态前向 (ms/条) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. 原论文基线 ListMLE**（Fu et al., 2024） | 纯 TF-IDF (2000) | 0.5806 | 0.7799 | 79.03% | 64.70% | 600.18 | 34.79% | 75.60% | 264.4K / 0.0015 |
| **2. + HTS-LTR 改进排序目标**（纯算法贡献） | 纯 TF-IDF (2000) | **0.6025** | **0.7981** | **80.12%** | 65.60% | **590.90** | **35.79%** | **77.78%** | 264.9K / 0.0018 |
| **3. + 4 维客观输入结构特征**（无人工词典） | TF-IDF + 4 维客观 | 0.6111 | 0.8052 | 80.55% | 67.80% | 588.36 | 36.07% | 78.39% | 265.4K / 0.0018 |
| **4. + REINFORCE 策略梯度对齐**（最终交付） | TF-IDF + 4 维客观 | **0.6123** | **0.8068** | **80.61%** | **67.90%** | **587.32** | **36.19%** | **78.64%** | **265.4K / 0.0018** |

> 注：稳态前向延迟为 CPU 上 10 次预热后 40 次前向推理的中位数（5,000 条批测）；仅按输入长度 `input_length` 排序的基线 $\tau_b = -0.1678$；在纯 TF-IDF 内部细分消融中，保对称 Breslow-ListMLE、长度差分布头与瑟斯顿不确定性调温均呈单调正向贡献（$\tau_b$ 依次为 `0.5806 → 0.5846 → 0.5989 → 0.6025`）。

结合图 4-1、图 4-2 与图 4-3，实验结果呈现出**清晰、紧凑且全部指标严格单调递增**的规律：

1. **纯算法改进在相同特征下贡献近七成总提升**：在完全相同的 2,000 维纯 TF-IDF 特征与 `[128, 64]` 单模型下，HTS-LTR 将测试集 Kendall's $\tau_b$ 从 **0.5806 跃升至 0.6025（+0.0219**，在 5,000 条测试集的 1,250 万对请求中多正确排序约 **27.4 万对**），批内平均完成时间直降 **9.28 步**，SJF 理论差距缩减率提升 **+2.18 个百分点**。
2. **客观结构特征与策略梯度对齐进一步推高上限**：拼接 4 维纯客观输入结构统计使 $\tau_b$ 提升至 **0.6111**、Top-20% 短请求召回跃升 **+3.1 个百分点**；随后的 REINFORCE 策略梯度微调（图 4-3）使采样队列平均奖励从 **76.27%** 稳步升至 **77.06%**，在不增加任何推理耗时的前提下将测试集批内平均完成时间再降 **1.04 步（累计 -12.86 步）**，SJF 理论差距缩减率达到 **78.64%**，最终 $\tau_b$ 达 **0.6123（较原论文基线累计 +0.0317）**。

![单模型训练损失与验证集排序相关性收敛曲线](../results/figures/predictor_training_curves.png)

*图 4-1 单模型训练联合损失（左）与验证集 Kendall's $\tau_b$（右）收敛曲线*

![4 步核心里程碑单模型消融对比](../results/figures/predictor_ablation_comparison.png)

*图 4-2 4 个核心里程碑在测试集排序相关性（左）与批内 SJF 理论等待时间收益（右）上的单调提升*

![REINFORCE 策略梯度微调曲线](../results/figures/predictor_rl_policy_gradient.png)

*图 4-3 REINFORCE 策略梯度对齐过程中的采样奖励（左）与验证集同步收益变化（右）*

### 4.3.2 十分位单调性校准检验

将测试集 5,000 条请求按最终交付预测分数升序均分为 10 个十分位组（每组 $n = 500$，表 4-2，图 4-4），各组真实输出长度中位数从最高优先级组 D1 的 **7.0 tokens** 严格单调递增至最低优先级组 D10 的 **113.0 tokens**（均值从 8.00 增至 128.71），首尾中位长度比值达 **16.1 倍**，直观验证了模型在生成前高置信度分离极短与极长请求的能力。

**表 4-2 测试集预测优先级十分位组的真实输出长度分布（每组 $n=500$）**

| 预测优先级组 | D1 (最优先) | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 (最后) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 真实输出中位数 (Tokens) | **7.0** | 11.0 | 15.0 | 21.0 | 33.0 | 53.0 | 67.0 | 80.0 | 86.0 | **113.0** |
| 真实输出均值 (Tokens) | **8.00** | 14.22 | 21.25 | 30.43 | 44.76 | 59.74 | 70.31 | 85.03 | 93.37 | **128.71** |

![单模型预测分数校准与十分位严格单调性检验](../results/figures/predictor_score_vs_length.png)

*图 4-4 测试集预测分数与真实对数长度分布（左）及十分位严格单调性检验（右）*

---

## 4.4 下游调度接口严格核对

最终由单个轻量模型 `models/hts_ltr_rl.pt` 生成的测试集预测文件 `results/predictions.csv` 已通过 `python -m src.predictor.predict --verify-only` 的全部 7 项自动化核对（记录存于 `results/tables/prediction_verification.json`）：

- **编码与表头**：UTF-8 BOM（`utf-8-sig`），首行字段为 `request_id,predicted_score`，无多余行索引；
- **请求 ID 严格一一对应**：共 5,000 行，无重复 ID，与 `data/processed/test.csv` 的 `request_id` 集合完全一致且行序完全对齐（`id_set_match = True`, `exact_order_match = True`）；
- **数值有效性及方向**：全部为有限实数，区间 $[0.988799,\; 5.993844]$，中位数 $3.905870$，与真实 `output_length` 显著正相关（$\tau_b = +0.6123 > 0$，桶级 $\tau_b = +0.6257$），严格遵循“越小越先执行”约定；
- **端到端推理开销**：单模型 CPU 推理总耗时 **0.0799 秒 / 5,000 条（0.0160 ms/请求）**；复运行 `python check_data.py` 输出 `PASS`。

---

## 本章核心参考文献（已核实，供组员 4 汇总）

1. Fu, Y., Zhu, S., Su, R., Qiao, A., Stoica, I., & Zhang, H. (2024). *Efficient LLM Scheduling by Learning to Rank*. Advances in Neural Information Processing Systems (NeurIPS 2024).
2. Xia, F., Liu, T.-Y., Wang, J., Zhang, W., & Li, H. (2008). *Listwise Approach to Learning to Rank: Theory and Algorithm*. Proceedings of the 25th International Conference on Machine Learning (ICML 2008), 1192–1199.
3. Breslow, N. (1974). *Covariance Analysis of Censored Survival Data*. Biometrics, 30(1), 89–99.
4. Lan, Y., Zhu, Y., Guo, J., Niu, S., & Cheng, X. (2014). *Position-Aware ListMLE: A Sequential Learning Process for Ranking*. Proceedings of the 30th Conference on Uncertainty in Artificial Intelligence (UAI 2014), 449–458.
5. Wang, X., Li, C., Golbandi, N., Bendersky, M., & Najork, M. (2018). *The LambdaLoss Framework for Ranking Metric Optimization*. Proceedings of the 27th ACM International Conference on Information and Knowledge Management (CIKM 2018), 1313–1322.
6. Kendall, A., & Gal, Y. (2017). *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* Advances in Neural Information Processing Systems (NeurIPS 2017), 5574–5584.
7. Thurstone, L. L. (1927). *A Law of Comparative Judgment*. Psychological Review, 34(4), 273–286.
8. Smith, W. E. (1956). *Various Optimizers for Single-Stage Production*. Naval Research Logistics Quarterly, 3(1-2), 59–66.
9. Singh, A., & Joachims, T. (2019). *Policy Learning for Fairness in Ranking*. Advances in Neural Information Processing Systems (NeurIPS 2019), 5426–5436.
10. Oosterhuis, H. (2021). *Computationally Efficient Optimization of Plackett-Luce Ranking Models for Relevance and Fairness*. Proceedings of the 44th International ACM SIGIR Conference (SIGIR 2021), 1023–1032.
11. Zheng, Z., Ren, X., Xue, F., Luo, Y., Jiang, X., & You, Y. (2023). *Response Length Perception and Sequence Scheduling: An LLM-Empowered LLM Inference Pipeline*. Advances in Neural Information Processing Systems (NeurIPS 2023).
12. Qiu, H., Mao, W., Patke, A., Cui, S., Jha, S., Wang, C., Franke, H., Kalbarczyk, Z. T., Başar, T., & Iyer, R. K. (2024). *Efficient Interactive LLM Serving with Proxy Model-based Sequence Length Prediction*. ACM SIGOPS / arXiv:2404.08509.
