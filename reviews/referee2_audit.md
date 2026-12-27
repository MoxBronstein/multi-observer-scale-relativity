# Paper 2 对抗性形式审稿与维护清单（Referee 2 + Proof Auditor）

- **对象**：Paper 2 — *Multi-Observer Scale Relativity: Conservation-Law Consensus, Finite-Resource Wigner's Friend, and Local Friendliness Phase Transitions*（`manuscript_en.tex` + `sim_stage20a` / `sim_stage20c` / `sim_stage21a` / `sim_stage21c`）
- **审稿日期**：2026-12-27
- **用途**：GitHub 仓库后续维护、定理边界收紧与证明补全对照表

## 修改优先级总览

- **P0（实质反例 / 必须限定适用域或修正公式）**：
  - [x] **条目 3（Theorem `thm:thermo_wigner` Part 2, L276）**：限定 $\Gamma_+\Gamma_-\equiv \Delta E_{\tun}^2$ 为二维有效双态 Liouvillian 恒等式（$N_R=4$ 完整 16D ULE 实测已有 `+13.77%` 偏差）；同时限定 $\Gamma_{W,\eff}^{(\loc)}\equiv 2\gamma_B\sum_\alpha|\langle E_0|\hat{Z}_\alpha^L|E_1\rangle|^2$ 仅适用于未局域化的对称猫态双态（在 $\epsilon_z=0.6, N_R=5$ 下该项崩塌 $58\times$ 至 `0.0864`，而对角项 $\sum|Z_{00}-Z_{11}|^2$ 暴涨至 `19.497`）。
  - [x] **条目 5（Theorem `thm:qrf_lf` Part 1, L58 / L364 / L531）**：将四个临界阈值（`1.1425, 0.7532, 1.3048, 0.9003`）明确限定为**连续高斯极限（$\Delta L_F\gg 1$）渐近阈值**（实测 $N_S=1$ 离散阶梯上单边阈值 $\eta_B^{(2)*}$ 漂移达 `+9.22%` nominal / `-18.43%` actual，$\eta_B^{(3)*}$ 漂移 `+4.44%` / `-7.58%`）。
  - [x] **条目 4（Corollary `cor:geom_mean`, L466–477）**：补齐三项成立前提（$\Gamma_W\gg 2\Delta E_{\tun}$、$\Pi_{\flip}\gg 1$、$\delta E\ll \Delta E_{\tun}$），明确 $\{X_\alpha^L\}$ 浴在 $H_{\scr,\mathrm{gen}}$ 下仍有微弱残余阻尼，并将 $H_{\scr,\mathrm{gen}}$ 上的 $50.6\times$ 延长标为有限 $N_R=4$ 模型内数值支持。
- **P1（证明跳步 / 必须补显式步骤）**：
  - [x] **条目 1（Lemma `lem:bilab`, L347）**：将“adding these three inequalities to $a_1 b_1 = 1$”改写为显式三步顺序代入，并显式标明每条不等式的联合分布上下文与 No-Signaling 跨上下文边缘等同（$\langle A_2\rangle_{2,2}=\langle A_2\rangle_{2,3}$、$\langle B_3\rangle_{3,3}=\langle B_3\rangle_{2,3}$）。
  - [x] **条目 2（Theorem `thm:consensus` Part 2, L150–154）**：补出 $[U_1, U_2]=0$ 的非扰动步骤，并在定理与实验映射中明确区分“非核条件读出”、“理想零赋值”与“未宣告核事件的有限寄存器计算基读出”（后者在 $N_F=1, N_{R_1}=N_{R_2}=2$ 下有 `0.0625` 无条件分歧尾）。
- **P2（强措辞一致性清理）**：
  - [x] **条目 6**：同步收紧 Abstract（L58）、Thm `thm:thermo_wigner`（L276）、Thm `thm:qrf_lf`（L364）、Cor `cor:geom_mean`（L472）及 Conclusions（L531）中的 `exact` 与 `parameter-free` 措辞。

## 一、对抗性证伪清单（每条一行）

1. **假设**：Lemma `lem:bilab`（L347）中将三条不等式直接相加到 $a_1 b_1=1$ 即可干净推出 $S_{\LF}^{(3)}\big|_{+1,+1}\le 4$—**需要的证据**：改写为显式三步顺序代入，并逐条标明每条不等式所处的条件联合分布上下文 $(A_2,B_2)$、$(A_3,B_3)$、$(A_2,B_3)$ 以及无信号条件（No-Signaling / Local Agency）对单边边缘期望的等同关系 $\langle A_2\rangle_{2,2}=\langle A_2\rangle_{2,3}$、$\langle B_3\rangle_{3,3}=\langle B_3\rangle_{2,3}$—**证伪条件**：直接相加会在不等式两侧同时残留 $\langle A_2\rangle - \langle B_3\rangle$，若不显式援引 No-Signaling 跨上下文边缘相等，该项无法消去（属明显证明跳步）—**建议验证命令**：`python3 -c "import sympy as sp; A2_22,A2_23,B2,A3,B3_33,B3_23,A2B2,A2B3,A3B3=sp.symbols('A2_22 A2_23 B2 A3 B3_33 B3_23 A2B2 A2B3 A3B3'); print((1+(B2+A2B2)+(A3B3-A3)+(A2_23+A2B3-B3_23)) - (1+(1+A2_22)+(1-B3_33)+1))"`。
2. **假设**：Theorem `thm:consensus` Part 2（L150–154）在共享 QRF 下对所有 $\eta_{\QRF}>0$ 与任意 $\rho_S$ 给出零分歧 $P_{\disagree}^{(\cond)}\equiv 0$—**需要的证据**：在证明中补出 $\hat{A}_1^{(\rel)}=\hat{A}_2^{(\rel)} \land R_1\perp R_2 \implies [U_1, U_2]=0$（第二次测量不扰动第一次的 $S+F$ 投影），并在定理陈述与实验映射中明确区分“条件非核投影”、“理想零赋值”与“未宣告核事件的有限寄存器计算基读出”三者—**证伪条件**：若不做非核投影而直接对有限寄存器（$N_{R_1}=N_{R_2}=2$）做计算基读出，核分支上未旋转的就绪态 $|+_{Y,L}\rangle^{\otimes N_R}$ 在 $N_F=1$ 时立刻产生 $0.0625$（多数表决下高达 $p_{\edge}/2=0.25$）的无条件分歧，并非无条件零分歧—**建议验证命令**：`python3 -c "import sim_stage20a_two_observer_consensus as s; print(s.full_register_crosscheck_and_energy())"`。
3. **假设**：Theorem `thm:thermo_wigner` Part 2（L276）的双态恒等式 $\Gamma_+\Gamma_-\equiv \Delta E_{\tun}^2$ 及重整化率 $\Gamma_{W,\eff}^{(\loc)}\equiv 2\gamma_B\sum_\alpha|\langle E_0|\hat{Z}_\alpha^L|E_1\rangle|^2$、$\Gamma_{W,\eff}^{(\coll)}\equiv 2\gamma_B|\langle E_0|\hat{M}_{R_1}|E_1\rangle|^2$ 在完整 $2^{N_R}$ 寄存器及通用 $Z_2$ 破缺（$\epsilon_z=0.6$）下仍成立—**需要的证据**：检验完整 16D ULE 谱的 $\Gamma_-^{\mathrm{full}}$ 与 $\Delta^2/\Gamma_{W,\eff}^{(\loc)}$ 偏差，并跨 $N_R=2\text{--}5$ 核验 $\epsilon_z=0.6$ 下 $|\langle E_0|\hat{Z}_\alpha^L|E_1\rangle|^2$ 与对角分裂 $|\langle E_0|\hat{Z}_\alpha^L|E_0\rangle-\langle E_1|\hat{Z}_\alpha^L|E_1\rangle|^2$—**证伪条件**：**两项均已定量证伪**；(a) 即使在严格 $Z_2$ 对称的 $N_R=4$ 完整 16D ULE 中，$\Gamma_-^{\mathrm{full}}=1.324\times 10^{-3}$ 与双态公式 $\Delta^2/\Gamma_{W,\eff}^{(\loc)}=1.164\times 10^{-3}$ 已有 **`+13.77%` 偏差**；(b) 在通用 $Z_2$ 破缺 $\epsilon_z=0.6$ 下，$N_R=5$ 时本征态局域化回单个 Néel 势阱，导致 $\sum_\alpha|\langle E_0|\hat{Z}_\alpha^L|E_1\rangle|^2$ 从裸值 $5$ **崩塌 $58\times$ 至 `0.0864`**（而对角纯退相干项 $\sum_\alpha|Z_{00}-Z_{11}|^2$ 暴涨至 `19.497`），L276 的重整化公式在大 $N_R$ 破缺对称下彻底失效—**建议验证命令**：调用 `sim_stage20c_wigner_thermo_complementarity.py` 计算 $\epsilon_z\in\{0,0.6\}, N_R\in\{2,3,4,5\}$ 的矩阵元与 `build_liouvillian` 精确本征值。
4. **假设**：Corollary `cor:geom_mean`（L466–477）给出的无参数几何平均律 $t_{\LF}^{(X)}\approx 1.3259\sqrt{t_{\LF}^{(Z,X)}\tau_F^{(Z,X)}}$ 与三时间尺度排序 $t_{\LF}^{(Z,X)}\ll t_{\LF}^{(X)}\ll \tau_F^{(Z,X)}$ 普遍适用于低能双态与通用 $Z_2$ 破缺寄存器 $H_{\scr,\mathrm{gen}}$—**需要的证据**：检查纯偶宇称 $\{X_\alpha^L\}$ 浴在 $H_{\scr,\mathrm{gen}}$ 下的完整 ULE 谱残余阻尼，并界定排序成立的窗口条件—**证伪条件**：在 $N_R=4, \epsilon_z=0.6, \beta_1=3.0$ 下，$\{X_\alpha^L\}$ 浴打破第二条零本征值（产生 $-2.02\times 10^{-5}$ 布居弛豫与 $-3.68\times 10^{-5}$ 双态相干阻尼）；且当 $N_R\ge 5$ 使 $Z_2$ 破缺偏置 $\delta E \gg \Delta E_{\tun}$ 时，指针不再按 $\cos(\Delta E_{\tun} t)$ 振荡，几何平均律失效；三尺度排序仅在 $\Gamma_W\gg 2\Delta E_{\tun}$、$\Pi_{\flip}\gg 1$ 且 $\delta E\ll\Delta E_{\tun}$ 的窄窗口内成立—**建议验证命令**：在 `sim_stage20c` / `sim_stage21c` 中对 `X_list` 构造完整 ULE 超算符并输出前 5 个最大实部本征值及 $N_R=4,5$ 下的 $m(t)$ 轨迹。
5. **假设**：Theorem `thm:qrf_lf` Part 1（L364）给出的四个阈值 $\eta_{\LF}^{(2)*}\approx 1.1425$、$\eta_B^{(2)*}\approx 0.7532$、$\eta_{\LF}^{(3)*}\approx 1.3048$、$\eta_B^{(3)*}\approx 0.9003$ 是“精确的、无参数的临界 QRF 阈值”（exact / parameter-free）—**需要的证据**：在物理单比特 $N_S=1$ 整数 Dicke 阶梯上用二分法求全部四个精确离散穿越点，与连续高斯公式比对—**证伪条件**：**在 $N_S=1$ 阶梯上单边阈值已显著偏离**；实测 $\eta_B^{(2)*}$ 的离散穿越偏移达 **`+9.22%`（nominal `0.8227`）/ `-18.43%`（actual `0.6144`）**，$\eta_B^{(3)*}$ 偏移达 **`+4.44%`（`0.9403`）/ `-7.58%`（`0.8321`）**；这四个常数仅是连续高斯渐近公式（$\Delta L_F\gg 1$ 或 $N_S=2$ cat 轨道），并非 $N_S=1$ 精确阈值—**建议验证命令**：`python3 -c "import sim_stage21a_qrf_lf_transition as s; [print(k, s.bisect_threshold(lambda e: s.eval_form1_pair(40.0, e, N_S=1)[k], 0.3, 2.5, t)) for k, t in [('S2_num', 2.0), ('S3_num', 4.0)]]"`。
6. **假设**：手稿中的 `exact`、`parameter-free`、`strictly` 等强限定词均未超出证明适用域—**需要的证据**：逐行对照 Abstract（L58）、Thm `thm:thermo_wigner`（L276）、Thm `thm:qrf_lf`（L364）、Cor `cor:geom_mean`（L472）与 Conclusions（L531）—**证伪条件**：**已检出 4 处越界**（L58/L531 将连续高斯渐近阈值称作 `exact 2- and 3-setting QRF thresholds`；L364 漏写连续高斯前提而宣称 `if and only if ... four parameter-free critical QRF thresholds`；L276 未限定 $\Gamma_{W,\eff}$ 公式仅适用于未局域化的对称猫态双态；L472 未限定几何平均律需 $\delta E\ll\Delta E_{\tun}$ 与 $\Gamma_W\gg 2\Delta E_{\tun}$）—**建议验证命令**：`grep -nE "\b(exact|strictly|parameter-free|identically)\b" manuscript_en.tex`。

## 二、关键定量与形式审计细则

### 1. Lemma `lem:bilab` 三步顺序代入修补（L347）
在 $(a_1, b_1)=(+1,+1)$ 处，$S_{\LF}^{(3)}\big|_{+1,+1} = 1 + \langle B_2 + A_2 B_2\rangle_{2,2} + \langle A_2 B_3\rangle_{2,3} + \langle A_3 B_3 - A_3\rangle_{3,3}$：
1. 在 $(A_2, B_2)$ 上，$(1+A_2)(1-B_2)\ge 0 \implies \langle B_2 + A_2 B_2\rangle_{2,2} \le 1 + \langle A_2\rangle_{2,2}$；
2. 在 $(A_3, B_3)$ 上，$(1+A_3)(1-B_3)\ge 0 \implies \langle A_3 B_3 - A_3\rangle_{3,3} \le 1 - \langle B_3\rangle_{3,3}$；代入得 $S_{\LF}^{(3)}\big|_{+1,+1} \le 3 + \langle A_2\rangle_{2,2} + \langle A_2 B_3\rangle_{2,3} - \langle B_3\rangle_{3,3}$；
3. 由 **No-Signaling（Local Agency）**，$\langle A_2\rangle_{2,2}=\langle A_2\rangle_{2,3}$ 且 $\langle B_3\rangle_{3,3}=\langle B_3\rangle_{2,3}$；再在 $(A_2, B_3)$ 上用 $(1-A_2)(1+B_3)\ge 0 \implies \langle A_2 + A_2 B_3 - B_3\rangle_{2,3} \le 1$，得 $S_{\LF}^{(3)}\big|_{+1,+1} \le 4$。

### 2. 共享 QRF 的“条件非核”与“零赋值 / 计算基读出”区分（Theorem `thm:consensus` Part 2）
- 补出 $\hat{A}_1^{(\rel)} = \hat{A}_2^{(\rel)} \land R_1\perp R_2 \implies [U_1, U_2]=0$，说明第二次测量不扰动第一次的 $S+F$ 投影。
- 明确区分三种约定：
  - **非核条件读出**：投影到 $\Pi_F^{(\bulk)}$（权重 $1-p_{\edge}$），$P_{\disagree}^{(\cond)}\equiv 0$；
  - **理想零赋值**：核事件赋 $0$，两观察者同步落入 $(0,0)$，无 $(+,-)$ 分歧，但非零有效率仅为 $1-p_{\edge}$（$N_F=1$ 时为 $50\%$）；
  - **有限寄存器计算基直接读出**：核分支上就绪态 $|+_{Y,L}\rangle^{\otimes N_R}$ 产生无条件分歧尾 $2p_{\edge}\cdot 2^{-(N_{R_1}+N_{R_2})}$（$N_F=1, N_{R_1}=N_{R_2}=2$ 时为 `0.0625`，多数表决下为 `0.25`）。

### 3. 双态重整化与完整 ULE 谱的定量证伪（Theorem `thm:thermo_wigner` Part 2）

| 构型 | $N_R$ | $\Delta E_{\tun}$ | $\sum_\alpha\|Z_{01}\|^2$（占裸 $N_R$ 比） | $\|M_{01}\|^2$（比值） | $\sum_\alpha\|Z_{00}-Z_{11}\|^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 严格 $Z_2$（$\epsilon_z=0$） | $4$ | $2.136\times 10^{-2}$ | $3.9210$（$98.0\%$） | $15.6838$（$4.000$） | $1.35\times 10^{-25}$ |
| 严格 $Z_2$（$\epsilon_z=0$） | $5$ | $1.501\times 10^{-4}$ | $4.9455$（$98.9\%$） | $24.7271$（$5.000$） | $1.83\times 10^{-20}$ |
| 破缺 $Z_2$（$\epsilon_z=0.6$） | $4$ | $1.645\times 10^{-2}$ | $3.7729$（$94.3\%$） | $15.0915$（$4.000$） | **$0.6700$** |
| 破缺 $Z_2$（$\epsilon_z=0.6$） | $5$ | $1.060\times 10^{-3}$ | **$0.0864$（$1.73\%$）** | **$0.4318$（$5.000$）** | **$19.497$** |

- $N_R=4$ 完整 16D ULE：$\epsilon_z=0$ 下 $\Gamma_-^{\mathrm{full}}=1.3241\times 10^{-3}$ vs. 双态预测 $\Delta^2/\Gamma_{W,\eff}^{(\loc)}=1.1638\times 10^{-3}$（`+13.77%`）；$\epsilon_z=0.6$ 下 $7.4848\times 10^{-4}$ vs. $7.1706\times 10^{-4}$（`+4.38%`）。
- $N_R=5, \epsilon_z=0.6$ 下本征态局域化回左右 Néel 势阱，L276 仅含非对角 $|\langle E_0|Z_\alpha|E_1\rangle|^2$ 的重整化公式崩塌 $58\times$，必须限定在对称猫态双态（$\delta E\ll \Delta E_{\tun}$）或补入对角纯退相干项。

### 4. 几何平均律的破缺对称边界（Corollary `cor:geom_mean`）
- $N_R=4, \beta_1=3.0$ 纯 $\{X_\alpha^L\}$ 浴完整 16D ULE：严格 $Z_2$ 存在两条精确零模（`0, 0`）与相干阻尼 `-5.38e-5`；破缺 $Z_2$（$\epsilon_z=0.6$）打破第二条零模（`-2.02e-5` 弛豫）并伴随 `-3.68e-5` 相干阻尼。
- Corollary 需显式限定 $\Gamma_W\gg 2\Delta E_{\tun}$、$\Pi_{\flip}\gg 1$、$\delta E\ll\Delta E_{\tun}$，并将 $H_{\scr,\mathrm{gen}}$ 上的 $50.6\times$ 延长标为有限 $N_R=4$ 模型内数值支持。

### 5. 连续高斯阈值 vs. $N_S=1$ 离散阶梯偏移（Theorem `thm:qrf_lf`）

| 阈值 | 连续高斯公式 | $N_S=1$ nominal（偏差） | $N_S=1$ actual（偏差） |
| :--- | :--- | :--- | :--- |
| $\eta_{\LF}^{(2)*}$（对称 2-setting） | $1.1425$ | $1.1512$（$+0.77\%$） | $1.1294$（$-1.15\%$） |
| $\eta_B^{(2)*}$（单边 2-setting） | $0.7532$ | **$0.8227$（$+9.22\%$）** | **$0.6144$（$-18.43\%$）** |
| $\eta_{\LF}^{(3)*}$（对称 3-setting） | $1.3048$ | $1.3068$（$+0.15\%$） | $1.3019$（$-0.22\%$） |
| $\eta_B^{(3)*}$（单边 3-setting） | $0.9003$ | **$0.9403$（$+4.44\%$）** | **$0.8321$（$-7.58\%$）** |

- 需将 Abstract（L58）、Theorem `thm:qrf_lf`（L364）和 Conclusions（L531）中的 `exact` / `parameter-free` 限定为**连续高斯极限渐近阈值**，同时保留 $N_F=1,2,3$ 二项自旋相干态的有限尺寸 loophole-free 零赋值阶梯（明确区分 full-spectrum $3.841<4$ 与 bulk-projected $3.454<4$，严格隔离 $N_F=1$ 伪后选择值 $2.828$）。
