# PROJECT EREBUS — JCP revision

**GO，交作者终核。A5 作者侧独立模拟评审建议接受本修订版。**

## 交付与验收

新五日周期起于北京时间 2026-12-08 16:28:56，硬截止为 12 月 13 日 16:28:56。按作者授权，G1 至 G5 依次验收，通过后提前开工。最终科研裁决时间为 2026-12-08 19:33:22（北京时间）。交付清单冻结时间为 2026-12-08T19:37:21+08:00，距 T0 3:08:25。最终压缩包的独立核验时间、整包 SHA-256 及关闭时刻另存项目 gates/G5-package-verification.json，避免文件包含自身哈希。整个研究工作在第一个 24 小时内完成，五道门均保存了证据。最长登记任务为 D2-G（0:17:25）；固定子智能体共 5 个，含主节点共 6 个，最大深度 2。云算力为 0 CU。

| 文件 | 内容 |
|---|---|
| main_jcp_revised.pdf、supplement_jcp_revised.pdf | 编译后的 19 页英文正文、20 页英文补充；同名 TeX、sections、figures 及参考文献齐备。 |
| reviewer_report_en.md、reviewer_report_zh.md | A5 作者侧独立最终复审。完整首轮深审位于 evidence/D4_FULL_DEEP_REVIEW_EN.md 与对应中文文件。 |
| revision_report.md、claim_evidence_matrix.csv、issue_closure.csv | 逐项修订、声明的证据等级与最终关闭状态。冻结候选的 issue_matrix.csv 保留了当时的待复核状态。 |
| reproduction_report.md、evidence/final_acceptance/ | 实际运行、环境、命令、初始失败及修复证据、对不可变候选的独立验收。 |
| data/、results/、src/、configs/、experiments/、tests/、checks/、SHA256SUMS | 历史与新数据、原始逐次结果、冻结协议、实现、回归与复现入口。 |

## 数学与数值结论

- S2 给出指定中性单淘汰过程的精确有限粒子通道方差。联合概率方差扩展限于同一谱系模型。S4 的 PRD 界要求中性谱系及不泄漏通道信息的条件化；完整物理时间记录有严格反例。IOWS 使用逐父代期望补偿，二阶矩结论另有条件。
- 384 次独立运行全部完成。在可比力计算量下，切向组漏检 2/64，单层对照 7/64。差为 −7.81 个百分点，95% 区间为 [−18.03, +1.57]。主要比较未分辨总体优劣。
- 固定几何的二维实验在最细网格上得到归一化深度差 +0.01396。求积敏感性范围跨零，只支持已算网格上的趋势。八维两臂分别出现 62 和 9 次总命中，各有 1,048,576 条轨迹，无截断；通道份额的差仍未分辨，完整八维承诺深度未测。
- 新的随机生产共花费 2,345,825,641 次力计算。E1/E3 共 220.64 秒，八维直接采样 392.485 秒，六个二维网格组累计 271.516 秒，精确 E4 运行 0.219 秒。各队列有并发，这些时间分开报告。主机为 Intel Xeon Gold 6133，单进程一线程、CPU 双精度。

## 作者需知

1. 未找到此前两份模拟外审报告的完整原文。逐项映射涵盖计划书可辨认的意见及本轮独立发现，不能核对缺失原文的逐句回应。
2. 全局非线性 SDE 的承诺深度匹配保持猜想；已证明的 Y 分岔结论有明确的乘积分离模型、确定性时钟或局部条件。网格、时间步及低命中率均限定推论。WE 与 REVO 按各自有限时域报告。
3. 历史总生产约 780 亿步；本轮核验原始文件、重算统计，并运行新注册的核心实验。历史缓冲区的跨种子依赖限制单独重播；本轮运行使用新适配器。原始 1,798 个文件在修订后再次逐字节哈希匹配。
4. 两次历史辅助验证的失败已留档：编辑期间读取到不稳定脚本，以及字体工具把 Type 3 字形误判为未嵌入。最终冻结副本的数值验证、逐页重编和字形检查均另有实测回执。封包时另以 A5 签收哈希核对双语复审，英文报告采用最后确认的措辞。
5. 最终复核仅评价本地作者侧版本。作者仍须独立检查数学、署名、披露和数据公开决定，并决定是否投稿。稿件及数据未上传、未投稿。

## English disposition

GO for final author examination. The independent author-side simulated review recommends acceptance of the revised version. The decision applies to the fixed, hashed scientific candidate. The final package adds the author-side referee reports, verification records and administrative closeout. Its inventory authenticates the actual delivered files. The mathematical restrictions, negative controls, target differences and unresolved conditional-share comparison remain in the manuscript.
